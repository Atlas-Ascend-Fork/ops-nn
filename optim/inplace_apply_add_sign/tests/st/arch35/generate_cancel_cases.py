#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""生成 InplaceApplyAddSign 相消点 KERNEL 通路 ST 用例(显式数值输入)。

针对 m_out / var_out 乘加融合(单次舍入)修复的看护: 在相消点(|var_out| 或 |m_out| 接近 0)上,
"两个乘积各自舍入再相加 / 相减"与"单次舍入"的结果在末位甚至符号上不同。期望值不在这里——
由 tests/assets/golden.py 在运行期按输入逐位计算(单次舍入模型 + binary_equal)。

产物(默认落本脚本同目录下的 data/, 该目录已被 .gitignore 忽略):
- data/<用例名>/input_{0..6}_<dtype>.npy   7 个输入(var, m, lr, alpha, sign_decay, beta, grad)
- data/ttk_kernel_inplace_apply_add_sign_st.csv  TTK Kernel 模式用例表(manual_input_binaries
                                           写生成时的绝对路径, 故不跟踪)

全部随机量由固定种子生成, 重新运行本脚本可逐字节复现同一组输入。

用法:
    python3 generate_cancel_cases.py [--output-dir <目录>]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

_ASSETS = Path(__file__).resolve().parent.parent.parent / "assets"
sys.path.insert(0, str(_ASSETS))
import golden as G  # noqa: E402

F32 = np.float32
SEED = 152
# 问题单float32 相消点单点证据(var_out: 单次舍入 0x39cd8ef6 而非逐步舍入的 0x39cc0000)
ISSUE_POINT_INDEX = 512
ISSUE_POINT = {
    "var": 97.61474609375,
    "m": -0.000473974272608757,
    "grad": -0.9761465191841125,
    "var_out_bits": 0x39CD8EF6,
}
DTYPE_NAME = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}
SCALAR_KEYS = ("lr", "alpha", "sign_decay", "beta")
# 问题单用例的标量(取值大, |lr*u|≈100, 相消点密集)
ISSUE_SCALARS = {"lr": -10.0, "alpha": 10.0, "sign_decay": -(2.0**-15), "beta": 0.0}
TYPICAL = {"lr": -0.01, "alpha": 0.001, "sign_decay": 0.0001, "beta": 0.9}
SWEEP_SCALARS = {"lr": 1.0, "alpha": 0.5, "sign_decay": 0.25, "beta": 0.1}
LARGE = {"lr": -10.0, "alpha": 10.0, "sign_decay": 2.0**-15, "beta": 0.001}
GENERAL_RANGES = {"var": (10.0, 1000.0), "m": (-0.001, 0.0), "grad": (-1.0, -0.01)}

# name, dtype, builder, n, scalars, 看护点
CASES = [
    (
        "ias_f32_cancel_var_issue_point",
        "float32",
        "issue_point",
        1024,
        ISSUE_SCALARS,
        "var_out 单次舍入: 含问题单单点元素(var_out 期望 0.000392071612, 逐步舍入为 0.000389099121)",
    ),
    (
        "ias_f32_cancel_var_exact_product",
        "float32",
        "var_cancel_exact",
        1000,
        ISSUE_SCALARS,
        "var_out 单次舍入: var = -fl32(c*grad) 的精确相消点(逐步舍入时 var_out 恒为 0); 尾块 mask",
    ),
    (
        "ias_f32_cancel_var_typical_scalars",
        "float32",
        "var_cancel_typical",
        1000,
        TYPICAL,
        "var_out 单次舍入: 常见标量(u、lr*u 有舍入)下的相消点 + m_out 融合; 尾块 mask",
    ),
    (
        "ias_f32_cancel_m_sign_sweep",
        "float32",
        "m_cancel_sweep",
        1000,
        SWEEP_SCALARS,
        "m_out 单次舍入: m_out 舍入到零 / 取号及其经 sign(m_out) 传入 var_out; 尾块 mask",
    ),
    (
        "ias_f32_random_general_multi_block",
        "float32",
        "random_general",
        2000,
        LARGE,
        "普通取值域逐位一致(大更新量标量); 2 个 block, 尾 block 的尾 tile 走 mask",
    ),
    (
        "ias_f16_cancel_var_large_update",
        "float16",
        "var_cancel_typical",
        1000,
        LARGE,
        "fp16 同路径(mOut==mIn 同址分支): fp32 域单次舍入 + RNE 回舍入; 尾块 mask",
    ),
    (
        "ias_f16_random_general",
        "float16",
        "random_general",
        1024,
        LARGE,
        "路径看护: fp16 同路径普通取值域(无修复前后判定力)",
    ),
    (
        "ias_bf16_cancel_var_large_update",
        "bfloat16",
        "var_cancel_typical",
        1000,
        LARGE,
        "bf16 同路径(mOut==mIn 同址分支): fp32 域单次舍入 + RNE 回舍入; 尾块 mask",
    ),
    (
        "ias_bf16_random_general",
        "bfloat16",
        "random_general",
        1024,
        LARGE,
        "路径看护: bf16 同路径普通取值域(无修复前后判定力)",
    ),
]


def mul(x, y):
    return np.multiply(x, y, dtype=F32)


def cast_dtype(x, dtype):
    if dtype == "float32":
        return np.asarray(x, dtype=F32)
    if dtype == "float16":
        return G.round_to_f16(x)
    return G.round_to_bf16(x)


def scalar_f32_in_dtype(x, dtype):
    """标量在用例 dtype 下的值, 再精确提升回 fp32(kernel 的标量计算在 fp32 域)。"""
    return F32(G.to_f32(cast_dtype(np.array([x], dtype=F32), dtype)).reshape(-1)[0])


def coeff_of_grad(m, grad, scalars, dtype):
    """返回 c = fl32(-lr*u), u = fl32(alpha + sign_decay*sign(grad)*sign(m_out)), m_out 取单次舍入模型。"""
    lr, alpha, sd, beta = (scalar_f32_in_dtype(scalars[k], dtype) for k in SCALAR_KEYS)
    omb = F32(1.0) - beta
    g_term = mul(omb, grad)
    m_out = G.fma32(np.full(m.shape, beta, dtype=F32), m, g_term)
    sign_term = mul(np.sign(grad), np.sign(m_out))
    u = np.add(mul(sign_term, sd), alpha, dtype=F32)
    return mul(u, F32(-lr))


def build_issue_point(rng, n, dtype, scalars):
    """问题单同款标量下的普通取值域随机输入, 并在固定下标放入问题单的相消点元素。"""
    (var, m, grad), meta = build_random_general(rng, n, dtype, scalars, GENERAL_RANGES)
    idx = ISSUE_POINT_INDEX
    var[idx] = F32(ISSUE_POINT["var"])
    m[idx] = F32(ISSUE_POINT["m"])
    grad[idx] = F32(ISSUE_POINT["grad"])
    # 自检: 该元素的单次舍入期望值即问题单登记的位型
    expect = np.uint32(ISSUE_POINT["var_out_bits"])
    scalars32 = [scalar_f32_in_dtype(scalars[k], dtype) for k in SCALAR_KEYS]
    got = G.model_single_rounding_f32(
        var[idx : idx + 1], m[idx : idx + 1], grad[idx : idx + 1], *scalars32
    )[0]
    if got.view(np.uint32)[0] != expect:
        raise RuntimeError(
            f"问题单点元素自检失败: var_out 位型 {got.view(np.uint32)[0]:#x}"
        )
    meta = dict(meta, issue_point_index=idx)
    return (var, m, grad), meta


def build_var_cancel(rng, n, dtype, scalars, exact_product):
    """var_out 相消构造: 令 var = −fl32(c·grad), 逐步舍入的 var_out = var − fl32(−c·grad) 恰为 0;
    单次舍入的 var_out = fma(c, grad, var) = 乘积 c·grad 的舍入残差(多数元素非零)。
    exact_product=False 时再混入 ±1 ulp 的邻居, 覆盖「小结果 + 末位差」的普通形态。"""
    g = rng.uniform(-1.0, 1.0, n).astype(F32)
    g = g * (np.abs(g) > 0.01) + F32(0.5) * (
        np.abs(g) <= 0.01
    )  # 避开 sign(grad)=0 附近
    g = cast_dtype(g, dtype)
    m = cast_dtype(rng.uniform(-1.0, 1.0, n).astype(F32), dtype)
    g32, m32 = G.to_f32(g), G.to_f32(m)
    c = coeff_of_grad(m32, g32, scalars, dtype)
    var32 = np.negative(mul(c, g32), dtype=F32)  # −fl32(c·grad)
    if not exact_product:
        k = np.arange(n) % 3
        var32 = np.where(k == 1, np.nextafter(var32, F32(np.inf), dtype=F32), var32)
        var32 = np.where(
            k == 2, np.nextafter(var32, F32(-np.inf), dtype=F32), var32
        ).astype(F32)
    var = cast_dtype(var32, dtype)
    text = "var = -fl32(c*grad)" if exact_product else "var = -fl32(c*grad) ± 1 ulp"
    return var, m, g, {"construction": text}


def build_random_general(rng, n, dtype, scalars, ranges):
    """普通取值域的随机输入。"""
    del scalars
    var = rng.uniform(*ranges["var"], n).astype(F32)
    m = rng.uniform(*ranges["m"], n).astype(F32)
    grad = rng.uniform(*ranges["grad"], n).astype(F32)
    out = tuple(cast_dtype(x, dtype) for x in (var, m, grad))
    return out, {"ranges": ranges}


def _find_grad_for_term(q, omb, dtype):
    """找 dtype 可表示的 g 使 fl32(omb*g) == q(在 fl32(q/omb) 附近 ±8 ulp 内搜索)。"""
    base = cast_dtype(np.divide(np.array([q], dtype=F32), omb, dtype=F32), dtype)
    for k in range(0, 9):
        for direction in (1, -1):
            g = base
            for _ in range(k):
                g = G.to_f32(g)
                g = cast_dtype(
                    np.nextafter(
                        g, F32(np.inf if direction > 0 else -np.inf), dtype=F32
                    ),
                    dtype,
                )
            if mul(G.to_f32(g), omb)[0] == q:
                return g[0]
    return None


def build_m_cancel_sweep(rng, n, dtype, scalars):
    """m_out 相消扫掠: 对每个基值 m 取 p = fl32(beta*m), 令梯度项 q = fl32((1-beta)*g) 取 −p 及其邻居。
    逐步舍入的 m_out = fl32(fl32(beta*m) + q)(q = −p 时恰为 0), 单次舍入的
    m_out = fma(beta, m, q) 为非零微小量, 二者在 0 / 符号 / 末位上不同, 并经 sign(m_out) 传入 var_out。"""
    beta = scalar_f32_in_dtype(scalars["beta"], dtype)
    omb = F32(1.0) - beta
    triples, tries = [], 0
    while len(triples) < n and tries < 100000:
        tries += 1
        m = cast_dtype(np.array([rng.uniform(1.0, 2.0)], dtype=F32), dtype)
        p = mul(G.to_f32(m), beta)[0]
        for j in range(-4, 5):
            if len(triples) >= n:
                break
            q = F32(-p)
            for _ in range(abs(j)):  # −p 及其上 / 下各 4 个邻居
                q = np.nextafter(q, F32(np.inf if j > 0 else -np.inf), dtype=F32)
            g = _find_grad_for_term(q, omb, dtype)
            if g is None:
                continue
            var = cast_dtype(np.array([rng.uniform(10.0, 1000.0)], dtype=F32), dtype)
            triples.append((var[0], m[0], g))
    if len(triples) < n:
        raise RuntimeError(f"m_out 相消扫掠只构造出 {len(triples)}/{n} 个元素")
    var, m, grad = (np.array([t[i] for t in triples]) for i in range(3))
    meta = {"construction": "q = fl32((1-beta)*g) near -fl32(beta*m)"}
    return var, m, grad, meta


def save_npy(path, arr):
    if arr.dtype.name == "bfloat16":
        arr = arr.view(np.dtype("V2"))  # TTK 的 bf16 .npy 存储约定(读回时 view 还原)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)


def generate(output_dir):
    rng = np.random.default_rng(SEED)
    rows = []
    for name, dtype, kind, n, scalars, guard in CASES:
        if kind == "issue_point":
            (var, m, grad), meta = build_issue_point(rng, n, dtype, scalars)
            scalar_shapes = {"lr": (), "alpha": (), "sign_decay": (1,), "beta": ()}
        elif kind == "var_cancel_exact":
            var, m, grad, meta = build_var_cancel(rng, n, dtype, scalars, True)
            scalar_shapes = {k: (1,) for k in SCALAR_KEYS}
        elif kind == "var_cancel_typical":
            var, m, grad, meta = build_var_cancel(rng, n, dtype, scalars, False)
            scalar_shapes = {k: (1,) for k in SCALAR_KEYS}
        elif kind == "random_general":
            (var, m, grad), meta = build_random_general(
                rng, n, dtype, scalars, GENERAL_RANGES
            )
            scalar_shapes = {k: (1,) for k in SCALAR_KEYS}
        else:
            var, m, grad, meta = build_m_cancel_sweep(rng, n, dtype, scalars)
            scalar_shapes = {k: (1,) for k in SCALAR_KEYS}
        dname = DTYPE_NAME[dtype]
        inputs = (
            [var, m]
            + [
                np.array(scalars[k], dtype=var.dtype).reshape(scalar_shapes[k])
                for k in SCALAR_KEYS
            ]
            + [grad]
        )
        case_dir = output_dir / name
        files = []
        for i, arr in enumerate(inputs):
            path = case_dir / f"input_{i}_{dname}.npy"
            save_npy(path, arr)
            files.append(str(path.resolve()))
        shapes = tuple(arr.shape for arr in inputs)
        rows.append(
            {
                "testcase_name": name,
                "op_name": "inplace_apply_add_sign",
                "input_shapes": repr(shapes),
                "input_dtypes": repr((dname,) * 7),
                "input_formats": repr(("ND",) * 7),
                "output_shapes": repr(((n,), (n,))),
                "output_dtypes": repr((dname, dname)),
                "output_formats": repr(("ND", "ND")),
                "attributes": "{}",
                "output_inplace_indexes": repr((0, 1)),
                "is_enabled": "True",
                "soc_series": repr(("Ascend950",)),
                "remark": guard,
                "manual_input_binaries": repr(tuple(files)),
            }
        )
        print(f"  {name}: dtype={dname} n={n} {meta}")
    csv_path = output_dir / "ttk_kernel_inplace_apply_add_sign_st.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), csv_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="输出目录(默认: 本脚本同目录下的 data/)",
    )
    args = parser.parse_args()
    count, csv_path = generate(args.output_dir.resolve())
    print(f"Generated {count} cases -> {csv_path}")
