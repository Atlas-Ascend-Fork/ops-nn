# Copyright (c) 2026 ops-nn contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""在 A2/A3 上直接验证普通归一化、SiLU 和 SiLU V2 的中心化方差，参数为修复库和可选的原始库。"""

import argparse
import ctypes as C
from itertools import product
from pathlib import Path

import torch
import torch_npu


PTR, SIZE, I64 = C.c_void_p, C.c_uint64, C.c_int64
TYPES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 27}


class GroupNorm:
    def __init__(self, library):
        self.op = C.CDLL(str(Path(library).resolve()))
        self.lib = C.CDLL("libnnopbase.so")
        self.lib.aclCreateTensor.argtypes = [
            C.POINTER(I64),
            SIZE,
            C.c_int,
            C.POINTER(I64),
            I64,
            C.c_int,
            C.POINTER(I64),
            SIZE,
            PTR,
        ]
        self.lib.aclCreateTensor.restype = PTR
        self.lib.aclDestroyTensor.argtypes = [PTR]

    def wrap(self, t):
        if t is None:
            return None
        shape = (I64 * t.ndim)(*t.shape)
        stride = (I64 * t.ndim)(*t.stride())
        assert t.is_contiguous() and t.is_npu and t.numel() > 0
        p = self.lib.aclCreateTensor(
            shape, t.ndim, TYPES[t.dtype], stride, 0, 2, shape, t.ndim, t.data_ptr()
        )
        assert p
        return p

    def run(self, x, weight, bias, groups, mode):
        y = torch.empty_like(x)
        n, c = x.shape[:2]
        m = torch.empty((n, groups), dtype=x.dtype, device=x.device)
        r = torch.empty_like(m)
        tensors = [self.wrap(t) for t in (x, weight, bias, y, m, r)]
        try:
            name = "aclnnGroupNorm"
            types = [PTR, PTR, PTR]
            values = tensors[:3]
            if mode == "普通":
                types += [I64, I64, I64]
                values += [n, c, x.numel() // (n * c)]
            else:
                name += "Silu" if mode == "融合" else "SiluV2"
            types += [I64, C.c_double]
            values += [groups, 1e-5]
            if mode.startswith("V2"):
                types.append(C.c_bool)
                values.append(mode == "V2开启")
            types += [PTR, PTR, PTR]
            values += tensors[3:]
            getws = getattr(self.op, name + "GetWorkspaceSize")
            getws.argtypes = types + [C.POINTER(SIZE), C.POINTER(PTR)]
            getws.restype = C.c_int
            stream = torch.npu.current_stream()
            stream.synchronize()
            size, executor = SIZE(), PTR()
            rc = getws(*values, C.byref(size), C.byref(executor))
            assert rc == 0, f"{name} 获取工作区失败，返回码 {rc}"
            workspace = torch.empty(size.value, dtype=torch.uint8, device=x.device)
            launch = getattr(self.op, name)
            launch.argtypes = [PTR, SIZE, PTR, PTR]
            launch.restype = C.c_int
            rc = launch(workspace.data_ptr(), size, executor, stream.npu_stream)
            assert rc == 0, f"{name} 执行失败，返回码 {rc}"
            stream.synchronize()
            return [t.cpu() if t is not None else None for t in (y, m, r)]
        finally:
            for p in tensors:
                if p is not None:
                    self.lib.aclDestroyTensor(p)


def check(lib, original):
    count = different = invalid = rejected = 0
    for dtype, spatial in product(
        (torch.float32, torch.float16, torch.bfloat16), ((7, 11), (32, 32))
    ):
        g = torch.Generator().manual_seed(215)
        shape = (2, 320, *spatial)
        groups = 32
        x = (32 + 0.01 * torch.randn(shape, generator=g)).to(dtype)
        if dtype == torch.bfloat16:
            x.fill_(1)
            x.flatten()[::16] += torch.finfo(dtype).eps
        z = x.double().reshape(2, groups, -1)
        mean = z.mean(-1)
        centered = z - mean.unsqueeze(-1)
        inv = (centered.square().mean(-1) + 1e-5).rsqrt()
        norm = (centered * inv.unsqueeze(-1)).reshape(shape)
        device = x.npu()
        for param, mode in product(
            ("同精", "混精", "无", "单权重", "单偏置", "混权重", "混偏置"),
            ("普通", "融合", "V2开启", "V2关闭"),
        ):
            if param.startswith("混") and (dtype == torch.float32 or mode == "普通"):
                continue
            pt = torch.float32 if param.startswith("混") else dtype
            w = (
                torch.linspace(0.5, 1.5, 320, dtype=pt)
                if param not in ("无", "单偏置", "混偏置")
                else None
            )
            b = (
                torch.linspace(-1.0, 1.0, 320, dtype=pt)
                if param not in ("无", "单权重", "混权重")
                else None
            )
            affine = norm if w is None else norm * w.double().reshape(1, -1, 1, 1)
            if b is not None:
                affine = affine + b.double().reshape(1, -1, 1, 1)
            target = (
                torch.nn.functional.silu(affine)
                if mode in ("融合", "V2开启")
                else affine
            )
            args = (
                device,
                w.npu() if w is not None else None,
                b.npu() if b is not None else None,
                groups,
                mode,
            )
            got = lib.run(*args)
            for actual, expected in zip(got, (target, mean, inv)):
                assert actual.dtype == dtype and actual.shape == expected.shape
                assert bool(actual.isfinite().all()), (shape, dtype, param, mode)
                tol = max(0.004, 2 * torch.finfo(dtype).eps)
                torch.testing.assert_close(
                    actual,
                    expected.to(dtype),
                    rtol=tol,
                    atol=tol,
                    msg=lambda e: f"{shape} {dtype} {param} {mode} {e}",
                )
            if original is not None:
                try:
                    old = original.run(*args)
                except AssertionError as error:
                    # 上游 A2/A3 的单侧 FP32 仿射参数会在工作区查询时被拒绝。
                    if param not in (
                        "混权重",
                        "混偏置",
                    ) or "获取工作区失败，返回码 161002" not in str(error):
                        raise
                    rejected += 1
                else:
                    invalid += int(any(not bool(t.isfinite().all()) for t in old))
                    different += int(
                        any(not torch.equal(a, b) for a, b in zip(old, got))
                    )
            count += 1
    print(
        "直接调用验证通过",
        count,
        "组，原版结果不同",
        different,
        "组，原版存在非有限值",
        invalid,
        "组",
    )
    print("原版拒绝单侧混精参数", rejected, "组")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    parser.add_argument("--orig")
    args = parser.parse_args()
    torch.set_num_threads(2)
    assert torch.npu.device_count() == 1
    torch_npu.npu.set_device(0)
    print("设备", torch.npu.get_device_name(), "目标库", Path(args.library).resolve())
    check(GroupNorm(args.library), GroupNorm(args.orig) if args.orig else None)
