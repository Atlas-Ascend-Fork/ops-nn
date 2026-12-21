# Copyright (c) 2026 ops-nn contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""直接验证 Softmax 的 FP32 输出与输入提精，参数为修复库和可选的原始库。"""

import argparse
import ctypes as C
from itertools import product
from pathlib import Path

import torch
import torch_npu


PTR, SIZE, I64 = C.c_void_p, C.c_uint64, C.c_int64
TYPES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 27}


class AclSoftmax:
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
        assert t.is_npu and t.storage_offset() == 0
        storage = (
            (I64 * t.ndim)(*t.shape) if t.is_contiguous() else (I64 * 1)(t.numel())
        )
        p = self.lib.aclCreateTensor(
            shape,
            t.ndim,
            TYPES[t.dtype],
            stride,
            0,
            2,
            storage,
            len(storage),
            t.data_ptr(),
        )
        assert p
        return p

    def run(self, x, dim, dtype, log=False, strided=False):
        y = torch.empty(x.shape, device=x.device, dtype=dtype)
        if strided:
            y = torch.empty(
                (*x.shape[:-2], x.size(-1), x.size(-2)), device=x.device, dtype=dtype
            ).transpose(-1, -2)
        tensors = [self.wrap(t) for t in (x, y)]
        try:
            name = "aclnnLogSoftmax" if log else "aclnnSoftmax"
            types = [PTR, I64, PTR]
            values = [tensors[0], dim, tensors[1]]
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
            return y.cpu()
        finally:
            for p in tensors:
                if p is not None:
                    self.lib.aclDestroyTensor(p)


def make(shape, dim, dtype, scene):
    g = torch.Generator().manual_seed(215 + sum(shape))
    x = torch.randn(shape, generator=g)
    if scene == "长尾":
        x.fill_(-20.0)
        x.select(dim, 0).zero_()
    elif scene == "均匀":
        x.zero_()
    elif scene == "尖峰":
        x.mul_(8.0)
    return x.to(dtype)


def delta(a, b):
    return float((a.double() - b.double()).abs().max()) if a.numel() else 0.0


def supported_dtypes():
    return (
        (torch.float16, torch.bfloat16)
        if torch.npu.is_bf16_supported()
        else (torch.float16,)
    )


def check(api, orig, strict, log_api):
    shapes = [
        ((3, 17), -1),
        ((2, 257, 11), 1),
        ((2, 127, 17), -2),
        ((3, 4097), 1),
        ((3, 32768), -1),
        ((2, 65537), -1),
    ]
    count = premature = changed = errors = 0
    for (shape, dim), dtype, scene in product(
        shapes, supported_dtypes(), ("随机", "长尾", "均匀", "尖峰")
    ):
        tag = ("x".join(map(str, shape)), dim, str(dtype).split(".")[-1], scene)
        try:
            data = make(shape, dim, dtype, scene)
            ref = data.double().softmax(dim)
            x = data.npu()
            fp32 = data.float().npu()
            promoted = api.run(x, dim, torch.float32)
            same = api.run(x, dim, dtype)
            direct = api.run(fp32, dim, torch.float32)
            log = log_api.run(x, dim, torch.float32, log=True) if log_api else None
            error, gap = delta(promoted, ref), delta(promoted, direct)
            late_cast = torch.equal(promoted, same.float())
            missing = int(((ref > 0.0) & (promoted == 0.0) & (direct != 0.0)).sum())
            print(
                "样本",
                *tag,
                "最大绝对差",
                error,
                "与先提精差",
                gap,
                "等于事后转换",
                late_cast,
                "额外下溢",
                missing,
                "LogSoftmax最大差",
                delta(log, data.double().log_softmax(dim)) if log_api else "未测",
                flush=True,
            )
            premature += int(late_cast and gap != 0.0)
            if orig:
                before = orig.run(x, dim, torch.float32)
                changed += int(not torch.equal(before, promoted))
                torch.testing.assert_close(
                    orig.run(x, dim, dtype), same, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    orig.run(fp32, dim, torch.float32), direct, rtol=0, atol=0
                )
            if strict:
                torch.testing.assert_close(promoted, direct, rtol=0, atol=0)
                torch.testing.assert_close(promoted, ref.float(), rtol=2e-5, atol=2e-7)
                assert missing == 0
            count += 1
        except Exception as ex:
            errors += 1
            print("异常", *tag, str(ex).splitlines()[0][:160], flush=True)
    print(
        "全部完成",
        count,
        "组，异常",
        errors,
        "组，发现提前舍入",
        premature,
        "组，与原版不同",
        changed,
        "组",
    )
    if strict:
        assert errors == premature == 0


def check_views(api, orig):
    count = 0
    for dtype, (shape, dim, transposed) in product(
        supported_dtypes(),
        (
            ((), -1, False),
            ((0, 5), 1, False),
            ((2, 0, 7), 1, False),
            ((2, 7, 11), -2, True),
            ((2, 257, 13), 1, True),
            ((2, 31, 64), -1, True),
        ),
    ):
        data = make(shape, dim, dtype, "随机")
        x = data.npu()
        if transposed:
            x = x.transpose(-1, -2).contiguous().transpose(-1, -2)
        promoted = api.run(x, dim, torch.float32, strided=transposed)
        direct = api.run(data.float().npu(), dim, torch.float32)
        torch.testing.assert_close(promoted, direct, rtol=0, atol=0)
        torch.testing.assert_close(
            promoted, data.double().softmax(dim).float(), rtol=2e-5, atol=2e-7
        )
        if orig:
            low = api.run(x, dim, dtype, strided=transposed)
            torch.testing.assert_close(
                low, orig.run(x, dim, dtype, strided=transposed), rtol=0, atol=0
            )
        count += 1
    print("标量、空维与转置输入输出通过", count, "组")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library")
    p.add_argument("--orig")
    p.add_argument("--log-library", help="提供同版本 LogSoftmax 库时一并测量其误差")
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    assert torch.npu.device_count() == 1
    torch_npu.npu.set_device(0)
    print("设备", torch.npu.get_device_name(), "加载", Path(args.library).resolve())
    lib = AclSoftmax(args.library)
    before = AclSoftmax(args.orig) if args.orig else None
    log_api = AclSoftmax(args.log_library) if args.log_library else None
    check(lib, before, args.strict, log_api)
    if args.strict:
        check_views(lib, before)
