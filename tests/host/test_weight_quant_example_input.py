# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Exercise the WeightQuantBatchMatmul example driver with CPU-only runtime stubs."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "experimental/matmul/weight_quant_batch_matmul_experiment/examples"
)
INPUTS = ("input_a.bin", "input_weight.bin", "input_antiquant_scale_fp16.bin")
SAMPLE = b"\x00\x00\x80\x3f"

ACL_STUB = """\
#pragma once
#include <cstring>
#include <cstdio>

enum aclDataType { ACL_FLOAT16, ACL_INT4 };
enum aclFormat { ACL_FORMAT_ND };
enum aclrtRunMode { ACL_HOST, ACL_DEVICE };
constexpr int ACL_SUCCESS = 0;

inline int aclInit(const char*) { return ACL_SUCCESS; }
inline int aclrtSetDevice(int) { return ACL_SUCCESS; }
inline int aclrtGetRunMode(aclrtRunMode* mode)
{
    *mode = ACL_HOST;
    return ACL_SUCCESS;
}
inline int aclrtResetDevice(int)
{
    std::puts("stub: reset");
    return ACL_SUCCESS;
}
inline int aclFinalize()
{
    std::puts("stub: finalize");
    return ACL_SUCCESS;
}
"""

RUNNER_STUB = """\
#pragma once
#include <cstdint>

#include "common.h"

struct OperatorDesc {
    void AddInputTensorDesc(aclDataType, size_t, const int64_t*, aclFormat) {}
    void AddOutputTensorDesc(aclDataType, size_t, const int64_t*, aclFormat) {}
};

class OpRunner {
public:
    explicit OpRunner(OperatorDesc*) {}
    ~OpRunner() { std::puts("stub: runner destroyed"); }
    bool Init() { return true; }
    bool RunOp()
    {
        std::puts("stub: launch");
        return true;
    }
    template <typename T>
    T* GetInputBuffer(size_t index) { return static_cast<T*>(inputs_[index]); }
    size_t GetInputSize(size_t index) const { return sizeof(inputs_[index]); }
    template <typename T>
    const T* GetOutputBuffer(size_t) const { return static_cast<const T*>(output_); }
    size_t GetOutputSize(size_t) const { return sizeof(output_); }

private:
    char inputs_[3][4]{};
    char output_[4] = {1, 2, 3, 4};
};
"""


class WeightQuantExampleInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "acl").mkdir()
        (root / "acl/acl.h").write_text(ACL_STUB, encoding="utf-8")
        (root / "op_runner.h").write_text(RUNNER_STUB, encoding="utf-8")
        cls.executable = root / "weight_quant_example"
        build = subprocess.run(
            [
                (
                    os.environ.get("CXX")
                    or shutil.which("clang++")
                    or shutil.which("g++")
                    or "c++"
                ),
                "-std=c++11",
                "-I",
                str(root),
                "-I",
                str(EXAMPLE / "inc"),
                str(EXAMPLE / "src/main.cpp"),
                str(EXAMPLE / "src/common.cpp"),
                "-o",
                str(cls.executable),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if build.returncode:
            raise RuntimeError(build.stdout + build.stderr)

    def run_sample(self, invalid=None, contents=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input").mkdir()
            (root / "build").mkdir()
            for name in INPUTS:
                data = contents if name == invalid else SAMPLE
                if data is not None:
                    (root / "input" / name).write_bytes(data)
            result = subprocess.run(
                [str(self.executable)],
                cwd=root / "build",
                capture_output=True,
                text=True,
                timeout=10,
            )
            output = root / "output/output_z.bin"
            return result, output.read_bytes() if output.exists() else None

    def assert_runtime_events(self, stdout, *, launched):
        events = [line for line in stdout.splitlines() if line.startswith("stub: ")]
        expected = ["stub: runner destroyed", "stub: reset", "stub: finalize"]
        if launched:
            expected.insert(0, "stub: launch")
        self.assertEqual(events, expected)

    def assert_input_fails(self, name, diagnostic, contents=None):
        result, output = self.run_sample(name, contents)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(diagnostic, result.stderr)
        self.assertIn("Set input data failed", result.stderr)
        self.assertNotIn("Set input success", result.stdout)
        self.assertIsNone(output)
        self.assert_runtime_events(result.stdout, launched=False)

    def test_missing_a(self):
        self.assert_input_fails(
            "input_a.bin", "failed to get file ../input/input_a.bin"
        )

    def test_missing_weight(self):
        self.assert_input_fails(
            "input_weight.bin", "failed to get file ../input/input_weight.bin"
        )

    def test_missing_antiquant_scale(self):
        self.assert_input_fails(
            "input_antiquant_scale_fp16.bin",
            "failed to get file ../input/input_antiquant_scale_fp16.bin",
        )

    def test_empty_input(self):
        self.assert_input_fails("input_weight.bin", "file size is 0", b"")

    def test_oversized_input(self):
        self.assert_input_fails(
            "input_antiquant_scale_fp16.bin",
            "file size is larger than buffer size",
            SAMPLE + b"\0",
        )

    def test_valid_inputs(self):
        result, output = self.run_sample()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertIn("Set input success", result.stdout)
        self.assertEqual(output, b"\x01\x02\x03\x04")
        self.assert_runtime_events(result.stdout, launched=True)


if __name__ == "__main__":
    unittest.main()
