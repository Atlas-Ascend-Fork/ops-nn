# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise empty-input tiling with an injected memset_s error on the host."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[2]
OPERATORS = {
    "hard_shrink_grad": "HardShrinkGrad",
    "hard_swish_v2": "HardSwishV2",
    "leaky_relu_grad_v2": "LeakyReluGradV2",
    "soft_plus_v2": "SoftPlusV2",
}

SDK_HEADERS = (
    "ascendc/host_api/tiling/template_argument.h",
    "log/log.h",
    "op_common/log/log.h",
    "op_common/op_host/util/math_util.h",
    "op_common/op_host/util/platform_util.h",
    "op_host/tiling_templates_registry.h",
    "op_host/tiling_util.h",
    "register/op_def_registry.h",
    "util/math_util.h",
)

SDK_STUB = r"""
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>

namespace ge {
enum graphStatus { GRAPH_SUCCESS, GRAPH_FAILED };
enum DataType { DT_FLOAT, DT_FLOAT16, DT_BF16 };

struct TypeUtils {
    static void GetDataTypeLength(DataType, uint32_t& length) { length = sizeof(float); }
};
}

namespace fe {
struct PlatFormInfos {};
}

namespace platform_ascendc {
enum class CoreMemType { UB };

struct PlatformAscendC {
    explicit PlatformAscendC(fe::PlatFormInfos*) {}
    int64_t GetCoreNumAiv() const { return 8; }
    void GetCoreMemSize(CoreMemType, uint64_t& size) const { size = 256 * 1024; }
    size_t GetLibApiWorkSpaceSize() const { return 0; }
};
}

namespace gert {
struct Shape {
    int64_t extent;
    size_t GetDimNum() const { return 1; }
    int64_t GetDim(size_t) const { return extent; }
    int64_t GetShapeSize() const { return extent; }
};

struct StorageShape {
    Shape shape{0};
    const Shape& GetStorageShape() const { return shape; }
    const Shape& GetOriginShape() const { return shape; }
};

struct InputDesc {
    ge::DataType GetDataType() const { return ge::DT_FLOAT; }
};

struct Attrs {
    template <typename T>
    const T* GetAttrPointer(size_t) const { return nullptr; }
    const float* GetFloat(size_t) const { return nullptr; }
};

struct TilingParseContext {};

struct TilingContext {
    explicit TilingContext(void* data) : tiling(data) {}

    fe::PlatFormInfos platform;
    StorageShape empty;
    InputDesc inputDesc;
    Attrs attrs;
    size_t workspace = 0;
    void* tiling;
    uint32_t blockDim = 0;
    unsigned keyWrites = 0;
    unsigned errors = 0;

    fe::PlatFormInfos* GetPlatformInfo() { return &platform; }
    const StorageShape* GetInputShape(size_t) const { return &empty; }
    const StorageShape* GetOutputShape(size_t) const { return &empty; }
    const InputDesc* GetInputDesc(size_t) const { return &inputDesc; }
    const Attrs* GetAttrs() const { return &attrs; }
    size_t* GetWorkspaceSizes(size_t) { return &workspace; }

    template <typename T>
    T* GetTilingData() { return static_cast<T*>(tiling); }

    void SetBlockDim(uint32_t value) { blockDim = value; }
    void SetTilingKey(uint64_t) { ++keyWrites; }
};
}

namespace Ops {
namespace NN::OpTiling {}
namespace Base {
inline int64_t CeilDiv(int64_t n, int64_t d) { return (n + d - 1) / d; }
inline int64_t FloorDiv(int64_t n, int64_t d) { return n / d; }
inline int64_t FloorAlign(int64_t n, int64_t d) { return FloorDiv(n, d) * d; }
inline int64_t GetUbBlockSize(gert::TilingContext*) { return 32; }
}
}

constexpr int EOK = 0;
static bool injectFailure;
static unsigned clearCalls;
static void* expectedDestination;
static size_t expectedSize;

inline int memset_s(void* dest, size_t destSize, int value, size_t count)
{
    if (dest != expectedDestination || destSize != expectedSize || count != expectedSize || value != 0) {
        return EINVAL;
    }
    ++clearCalls;
    if (injectFailure) {
        return EINVAL;
    }
    std::memset(dest, value, count);
    return EOK;
}

#define OP_CHECK_IF(condition, log, action) \
    do {                                   \
        if (condition) {                   \
            log;                           \
            action;                        \
        }                                  \
    } while (false)
#define OP_CHECK_NULL_WITH_CONTEXT(ctx, ptr) \
    OP_CHECK_IF((ptr) == nullptr, OP_LOGE(ctx, "null pointer"), return ge::GRAPH_FAILED)
#define OP_LOGE(ctx, ...) (++(ctx)->errors)
#define OP_LOGI(ctx, ...) ((void)0)

struct TilingRegistration {
    static TilingRegistration Tiling(ge::graphStatus (*)(gert::TilingContext*)) { return {}; }
    template <typename T>
    TilingRegistration TilingParse(ge::graphStatus (*)(gert::TilingParseContext*)) { return {}; }
};

#define IMPL_OP_OPTILING(name) static const auto registration = TilingRegistration()
#define GET_TPL_TILING_KEY(value) (value)
#define ASCENDC_TPL_ARGS_DECL(...)
#define ASCENDC_TPL_SEL(...)
#define ASCENDC_TPL_SEL_PARAM(ctx, dtype, buffer) (ctx)->SetTilingKey((dtype) + (buffer))
"""

HARNESS = r"""
int main(int argc, char**)
{
    injectFailure = argc > 1;
    TilingData data{};
    unsigned char original[sizeof(data)];
    std::memset(&data, 0x5a, sizeof(data));
    std::memcpy(original, &data, sizeof(data));
    expectedDestination = &data;
    expectedSize = sizeof(data);

    gert::TilingContext context(&data);
    const auto status = RunTiling(&context);
    if (clearCalls != 1) {
        std::fprintf(stderr, "expected one valid memset_s call, observed %u\n", clearCalls);
        return 1;
    }
    if (injectFailure) {
        if (status != ge::GRAPH_FAILED) {
            std::fprintf(stderr, "memset_s returned non-EOK: got status %d, expected GRAPH_FAILED\n", status);
            return 1;
        }
        if (context.errors != 1 || context.blockDim != 0 || context.keyWrites != 0 ||
            std::memcmp(original, &data, sizeof(data)) != 0) {
            std::fputs("expected one error log and no tiling output after memset_s failed\n", stderr);
            return 1;
        }
    } else if (status != ge::GRAPH_SUCCESS || context.errors != 0 || context.blockDim != 1) {
        std::fputs("expected successful empty-input tiling with one block after memset_s returned EOK\n", stderr);
        return 1;
    }
    return 0;
}
"""


class ActivationTilingMemsetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "tiling_sdk_stub.h").write_text(SDK_STUB, encoding="utf-8")
        for header in SDK_HEADERS:
            path = root / header
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('#include "tiling_sdk_stub.h"\n', encoding="utf-8")

        compiler = shlex.split(
            os.environ.get("CXX")
            or shutil.which("g++")
            or shutil.which("clang++")
            or "c++"
        )
        cls.executables = {}
        for op, name in OPERATORS.items():
            source = f"experimental/activation/{op}/op_host/{op}_tiling.cpp"
            wrapper = root / f"{op}.cpp"
            wrapper.write_text(
                f'#include "{source}"\n'
                f"using TilingData = {name}TilingData;\n"
                f"constexpr auto RunTiling = optiling::{name}TilingFunc;\n" + HARNESS,
                encoding="utf-8",
            )
            executable = root / op
            build = subprocess.run(
                [
                    *compiler,
                    "-std=c++17",
                    "-I",
                    str(root),
                    "-I",
                    str(REPO),
                    str(wrapper),
                    "-o",
                    str(executable),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if build.returncode:
                raise RuntimeError(f"{source}\n{build.stdout}{build.stderr}")
            cls.executables[op] = executable

    def run_tiling(self, op, *args):
        result = subprocess.run(
            [str(self.executables[op]), *args],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, f"{op}: {result.stdout}{result.stderr}")

    def test_hard_shrink_grad_propagates_memset_failure(self):
        self.run_tiling("hard_shrink_grad", "fail")

    def test_hard_swish_v2_propagates_memset_failure(self):
        self.run_tiling("hard_swish_v2", "fail")

    def test_leaky_relu_grad_v2_propagates_memset_failure(self):
        self.run_tiling("leaky_relu_grad_v2", "fail")

    def test_soft_plus_v2_propagates_memset_failure(self):
        self.run_tiling("soft_plus_v2", "fail")

    def test_empty_input_succeeds_when_memset_succeeds(self):
        for op in OPERATORS:
            self.run_tiling(op)


if __name__ == "__main__":
    unittest.main()
