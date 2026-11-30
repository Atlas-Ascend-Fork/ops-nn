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
"""
Test for the Sleep operator using the ACLNN C API.

The custom operator package is installed and discovered by the framework: torch_npu
loads every vendor aclnn library under ASCEND_CUSTOM_OPP_PATH / opp/vendors on the first
NPU kernel launch, and hands out the current device and stream. This script therefore
never names or dlopen()s a library itself; it looks the aclnn entry points up among the
modules the framework has already loaded.

Install the custom package first, then run:

    bash build.sh --pkg --experimental --ops=sleep --vendor_name=custom
    ./build_out/cann-ops-nn-custom_linux*.run --force
    python3 test_sleep_aclnn.py
"""

import ctypes
import os
import time

import torch
import torch_npu


# ACL status code for success.
ACL_SUCCESS = 0


# dl_iterate_phdr(struct dl_phdr_info*, size_t, void*) walks the shared objects the
# dynamic linker has loaded for this process. Only the leading fields of
# struct dl_phdr_info are declared: the callback reads dlpi_name and nothing beyond
# it, and a partial layout keeps the declaration independent of the ABI details that
# follow it.
class _DlPhdrInfo(ctypes.Structure):
    _fields_ = [
        ("dlpi_addr", ctypes.c_void_p),
        ("dlpi_name", ctypes.c_char_p),
    ]


_DL_ITERATE_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(_DlPhdrInfo), ctypes.c_size_t, ctypes.c_void_p
)


def _is_aclnn_library(path):
    """Tell whether a loaded object is one of the aclnn libraries the framework loads.

    Matched on the file name rather than on a library name, so this script does not
    depend on which vendor supplied the operator package.
    """
    return os.path.isabs(path) and os.path.splitext(path)[0].endswith("_opapi")


def _loaded_aclnn_libraries():
    """Return the aclnn libraries the dynamic linker has loaded into this process."""
    libraries = set()

    def collect(info, size, data):
        name = info.contents.dlpi_name
        # The main program is reported with an empty name; only shared objects
        # carry a path.
        if name:
            path = os.fsdecode(name)
            if _is_aclnn_library(path):
                libraries.add(path)
        return 0

    # dl_iterate_phdr is exported by the C library, which ctypes.CDLL(None) resolves
    # through the global symbol scope.
    ctypes.CDLL(None).dl_iterate_phdr(_DL_ITERATE_CALLBACK(collect), None)
    return sorted(libraries)


_ACLNN_SLEEP_ENTRY = "aclnnSleepGetWorkspaceSize"


def _find_aclnn_sleep(libraries):
    """Return the loaded library exporting the aclnnSleep entry points, or None."""
    for path in libraries:
        # RTLD_NOLOAD attaches to the module the framework already mapped instead of
        # loading it again. A path the linker cannot match is skipped rather than
        # aborting the search, so one unusable candidate cannot hide the others.
        try:
            lib = ctypes.CDLL(path, mode=os.RTLD_LAZY | os.RTLD_NOLOAD)
        except OSError:
            continue
        if hasattr(lib, _ACLNN_SLEEP_ENTRY):
            return lib
    return None


def load_aclnn():
    """Resolve aclnnSleep from the libraries the framework loaded.

    torch_npu maps the vendor aclnn libraries when it launches its first kernel, so
    warm up when aclnnSleep is not resolvable yet. Allocation alone (torch.empty)
    does not trigger the load.
    """
    torch.npu.set_device(0)

    libraries = _loaded_aclnn_libraries()
    lib = _find_aclnn_sleep(libraries)
    if lib is not None:
        return lib

    # The vendor libraries are loaded, but none of them exports aclnnSleep yet, so the
    # operator package may simply not have been touched by the framework.
    torch.randn(1, device="npu").add_(1)
    torch.npu.synchronize()
    libraries = _loaded_aclnn_libraries()

    lib = _find_aclnn_sleep(libraries)
    if lib is not None:
        return lib

    if not libraries:
        raise RuntimeError(
            "torch_npu did not load any vendor aclnn library. Install the custom operator "
            "package built with --experimental, and make sure ASCEND_CUSTOM_OPP_PATH or "
            "opp/vendors points at it."
        )
    raise RuntimeError(
        "aclnnSleep was not found in %s. The installed custom package does not contain "
        "the Sleep operator." % ", ".join(libraries)
    )


def test_sleep():
    """Test the aclnnSleep operator."""

    print("=" * 60)
    print("Sleep Operator ACLNN API Test")
    print("=" * 60)

    print("\nResolving aclnnSleep from the libraries loaded by the framework...")
    libaclnn = load_aclnn()
    print("aclnnSleep resolved.")

    libaclnn.aclnnSleepGetWorkspaceSize.argtypes = [
        ctypes.c_int64,  # cycles
        ctypes.POINTER(ctypes.c_uint64),  # workspaceSize
        ctypes.POINTER(ctypes.c_void_p),  # executor
    ]
    libaclnn.aclnnSleepGetWorkspaceSize.restype = ctypes.c_int

    libaclnn.aclnnSleep.argtypes = [
        ctypes.c_void_p,  # workspace
        ctypes.c_uint64,  # workspaceSize
        ctypes.c_void_p,  # executor
        ctypes.c_void_p,  # stream
    ]
    libaclnn.aclnnSleep.restype = ctypes.c_int

    # The device and stream are owned by torch_npu; no aclInit/aclrtSetDevice here.
    stream = ctypes.c_void_p(torch_npu.npu.current_stream().npu_stream)

    # freq = 1650 MHz, expected time = cycles / 1.65e9
    FREQ_HZ = 1.65e9
    test_cycles = [0, 165000, 1650000, 16500000, 165000000, 1650000000]
    print(f"\n--- Test Cases (freq = {FREQ_HZ / 1e6:.0f} MHz) ---")

    for cycles in test_cycles:
        workspace_size = ctypes.c_uint64(0)
        executor = ctypes.c_void_p(0)

        ret = libaclnn.aclnnSleepGetWorkspaceSize(
            ctypes.c_int64(cycles), ctypes.byref(workspace_size), ctypes.byref(executor)
        )
        assert ret == ACL_SUCCESS, f"GetWorkspaceSize failed for cycles={cycles}: {ret}"
        assert workspace_size.value == 0, (
            f"Expected workspaceSize=0, got {workspace_size.value}"
        )

        workspace_addr = ctypes.c_void_p(0)

        start = time.time()
        ret = libaclnn.aclnnSleep(workspace_addr, workspace_size, executor, stream)
        assert ret == ACL_SUCCESS, f"Sleep failed for cycles={cycles}: {ret}"

        torch.npu.synchronize()

        elapsed = time.time() - start
        expected = cycles / FREQ_HZ
        print(
            f"  sleep({cycles:>12d}) -> OK  elapsed: {elapsed:.4f}s  expected: {expected:.4f}s"
        )

    print("\n" + "=" * 60)
    print("All Sleep operator tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    test_sleep()
