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
Test for the Sleep operator in a torch program.

Sleep has no tensor inputs or outputs, so it cannot be dispatched to the NPU backend
by Torch's dispatcher: with no tensor argument there is no device to dispatch on.
The aclnnSleep entry points are therefore called directly, but the custom operator
package itself is discovered by the framework -- torch_npu loads the vendor aclnn
libraries and owns the device and stream, so nothing here names or dlopen()s a
library.

Install the custom package first, then run:

    bash build.sh --pkg --experimental --ops=sleep --vendor_name=custom
    ./build_out/cann-ops-nn-custom_linux*.run --force
    python3 test_sleep_pybind.py
"""

import ctypes
import os
import sys
import time

import torch
import torch_npu


# ACL status code for success.
ACL_SUCCESS = 0

# Resolved aclnnSleep module, cached for the process lifetime.
_ACLNN_SLEEP = None


# ============================================================
# ACLNN API resolved from the libraries the framework loaded
# ============================================================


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
        if not hasattr(lib, _ACLNN_SLEEP_ENTRY):
            continue
        lib.aclnnSleepGetWorkspaceSize.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.aclnnSleepGetWorkspaceSize.restype = ctypes.c_int
        lib.aclnnSleep.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.aclnnSleep.restype = ctypes.c_int
        return lib
    return None


def _load_aclnn_sleep():
    """Resolve aclnnSleep among the loaded libraries, once per process.

    torch_npu maps the vendor aclnn libraries when it launches its first kernel, so
    warm up when aclnnSleep is not resolvable yet. Allocation alone (torch.empty)
    does not trigger the load.
    """
    global _ACLNN_SLEEP

    if _ACLNN_SLEEP is not None:
        return _ACLNN_SLEEP

    torch.npu.set_device(0)

    libraries = _loaded_aclnn_libraries()
    lib = _find_aclnn_sleep(libraries)
    if lib is None:
        # The vendor libraries are loaded, but none of them exports aclnnSleep yet, so
        # the operator package may simply not have been touched by the framework.
        torch.randn(1, device="npu").add_(1)
        torch.npu.synchronize()
        libraries = _loaded_aclnn_libraries()
        lib = _find_aclnn_sleep(libraries)

    if lib is None:
        if not libraries:
            raise RuntimeError(
                "torch_npu did not load any vendor aclnn library. Install the custom "
                "operator package built with --experimental, and make sure "
                "ASCEND_CUSTOM_OPP_PATH or opp/vendors points at it."
            )
        raise RuntimeError(
            "aclnnSleep was not found in %s. The installed custom package does not "
            "contain the Sleep operator." % ", ".join(libraries)
        )

    _ACLNN_SLEEP = lib
    return lib


class SleepOp:
    """Python wrapper for the Sleep operator backed by the framework-loaded aclnn."""

    def sleep(self, cycles):
        """Execute sleep on the NPU device."""
        libaclnn = _load_aclnn_sleep()

        workspace_size = ctypes.c_uint64(0)
        executor = ctypes.c_void_p(0)

        ret = libaclnn.aclnnSleepGetWorkspaceSize(
            ctypes.c_int64(cycles), ctypes.byref(workspace_size), ctypes.byref(executor)
        )
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclnnSleepGetWorkspaceSize failed: {ret}")

        assert workspace_size.value == 0, (
            f"Expected workspaceSize=0, got {workspace_size.value}"
        )

        # The device and stream are owned by torch_npu; no aclInit/aclrtSetDevice here.
        stream = ctypes.c_void_p(torch_npu.npu.current_stream().npu_stream)

        ret = libaclnn.aclnnSleep(
            ctypes.c_void_p(0),  # workspace
            workspace_size,
            executor,
            stream,
        )
        if ret != ACL_SUCCESS:
            raise RuntimeError(f"aclnnSleep failed: {ret}")

        return True


# ============================================================
# Torch-like interface: torch.npu.sleep(cycles)
# ============================================================


def _monkey_patch_torch_sleep():
    """Monkey-patch torch to provide torch.npu.sleep() for compatibility."""
    _sleep_op = SleepOp()

    def npu_sleep(cycles):
        """Sleep for `cycles` device cycles. Compatible with torch.cuda._sleep."""
        if not torch.npu.is_available():
            raise RuntimeError("NPU device not available")
        _sleep_op.sleep(cycles)

    # Attach to torch.npu module
    torch.npu.sleep = npu_sleep
    return npu_sleep


# ============================================================
# Test functions
# ============================================================


def test_direct_aclnn():
    """Test the Sleep operator via the aclnn API."""
    print("=" * 60)
    print("Test 1: ACLNN API")
    print("=" * 60)

    op = SleepOp()
    FREQ_HZ = 1.65e9  # 1650 MHz
    test_cycles = [0, 165000, 1650000, 16500000, 165000000, 1650000000]

    for cycles in test_cycles:
        start = time.time()
        op.sleep(cycles)
        torch.npu.synchronize()
        elapsed = time.time() - start
        expected = cycles / FREQ_HZ
        print(
            f"  sleep({cycles:>12d}) -> OK  elapsed: {elapsed:.4f}s  expected: {expected:.4f}s"
        )

    print("ACLNN API test passed.\n")


def test_torch_interface():
    """Test the torch.npu.sleep interface."""
    print("=" * 60)
    print("Test 2: Torch Interface (torch.npu.sleep)")
    print("=" * 60)

    _monkey_patch_torch_sleep()

    assert hasattr(torch.npu, "sleep"), "torch.npu.sleep not registered"
    print("torch.npu.sleep interface registered.")

    FREQ_HZ = 1.65e9
    test_cycles = [0, 165000, 1650000, 165000000]
    for cycles in test_cycles:
        start = time.time()
        torch.npu.sleep(cycles)
        torch.npu.synchronize()
        elapsed = time.time() - start
        expected = cycles / FREQ_HZ
        print(
            f"  torch.npu.sleep({cycles:>12d}) -> OK  elapsed: {elapsed:.4f}s  expected: {expected:.4f}s"
        )

    print("Torch interface test passed.\n")


def test_stream_context():
    """Test sleep within a custom stream context."""
    print("=" * 60)
    print("Test 3: Stream Context Test")
    print("=" * 60)

    _monkey_patch_torch_sleep()

    with torch.npu.device(0):
        # Test in default stream
        print("Default stream: ", end="")
        torch.npu.sleep(100000)
        torch.npu.synchronize()
        print("OK")

        # Test in custom stream
        print("Custom stream:  ", end="")
        s = torch_npu.npu.Stream()
        with torch_npu.npu.stream(s):
            torch.npu.sleep(100000)
        torch.npu.synchronize()
        print("OK")

    print("Stream context test passed.\n")


def test_multiple_calls():
    """Test multiple consecutive sleep calls."""
    print("=" * 60)
    print("Test 4: Multiple Consecutive Calls")
    print("=" * 60)

    _monkey_patch_torch_sleep()

    for i in range(5):
        # Simulate a typical usage pattern of test kernels
        torch.npu.sleep(100000)
        # In real tests, you'd interleave with other operations
        a = torch.randn(100, 100, device="npu")
        b = torch.randn(100, 100, device="npu")
        c = a + b
        assert c.shape == (100, 100), f"Unexpected result shape: {c.shape}"
        print(f"  Iteration {i + 1}: sleep + compute -> OK")

    torch.npu.synchronize()
    print("Multiple calls test passed.\n")


def main():
    """Main test entry point."""
    if not torch.npu.is_available():
        print("SKIP: NPU device not available")
        return 1

    print(f"Device: {torch_npu.npu.get_device_name()}")
    print(f"Torch:  {torch.__version__}")
    print()

    try:
        test_direct_aclnn()
        test_torch_interface()
        test_stream_context()
        test_multiple_calls()
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback

        traceback.print_exc()
        return 1

    print("=" * 60)
    print("All Sleep operator tests passed!")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
