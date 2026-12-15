#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""thnn_fused_gru_cell_backward — ThnnFusedGruCellGrad 统一 golden（单文件覆盖全部通路）。

一个文件注册全部 TestSpec：
  - aclnn / GEIR / kernel：公式 golden（grad_hy + storage(B,5H) → 五路梯度），
    逐字复刻 aten::_thnn_fused_gru_cell_backward CUDA kernel 的连乘尾序；
  - e2e：CPU 前向捕获 ws 五段（torch.nn.GRUCell 承载，零 torch._VF），经
    saved_tensors_hooks 注入 NPU 和 GPU 两腿的反向——两腿反向输入（ws/原始输入/
    grad_hy）完全相等；CPU golden 升精度域 fp16/bf16→fp32、fp32→fp64；
  - third_party：公式轮用 aten CUDA 融合反向实拍（gru_cell_backward_ref），
    e2e 轮用同款 torch.nn 复合在 GPU 执行（gru_cell_backward）。

精度标准：cross_check L0（全部通路，TTK comparison LEVEL_PRESETS）。
"""

import os
import sys
import types

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

# e2e Stage B（失败用例配置重跑）：环境变量开启 NPU matmul FP32 群组累加（FORCE_GRP_ACC_FOR_FP32）。
# 仅 NPU 进程生效；golden 为 CPU 数学、CUDA 腿无 torch_npu，均不受影响。
if os.environ.get("TTK_E2E_FORCE_GRP_ACC") == "1":
    try:
        import torch_npu

        torch_npu.npu.matmul.cube_math_type = (
            torch_npu.npu.CubeMathType.FORCE_GRP_ACC_FOR_FP32
        )
    except (ImportError, AttributeError):
        pass

# TestSpec 注册：aclnn 按 api_name，GEIR/kernel 按 op_name，e2e 按 api_name 查找。
__spec__ = {
    "aclnnThnnFusedGruCellBackward": "ThnnFusedGruCellGradTestSpec",
    "thnn_fused_gru_cell_grad": "ThnnFusedGruCellGradTestSpec",
    "thnn_fused_gru_cell_backward.gru_cell_backward": "ThnnGruCellBackwardE2ESpec",
}

# numpy dtype → torch dtype（bf16 走位桥；float64 为 Promote fp32→fp64 所需）
_NP_TO_TORCH = {
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float16): torch.float16,
    np.dtype(np.float64): torch.float64,
}

# CPU golden 升精度映射（fp16/bf16→fp32、fp32→fp64）
_PROMOTE = {
    "float16": torch.float32,
    "bfloat16": torch.float32,
    "float32": torch.float64,
    "float64": torch.float64,
}


def _is_bf16(dtype) -> bool:
    return "bfloat16" in str(dtype)


def _as_bool(value) -> bool:
    """has_bias 属性归一（CSV / attr 可能给 str / np.bool_ / int）。"""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return bool(value)


def _to_fp32_torch(x):
    """输入归一为 torch.Tensor（Promote 兼容：保持收到的 dtype，不收窄回 fp32）。

    返回 ``(tensor, 原始dtype, 是否torch输入)``：
      - torch.Tensor：``.detach().contiguous()``（aclnn/e2e 路径）；
      - numpy.ndarray：``from_numpy``；bf16（ml_dtypes）经 int16 位桥无损转 torch.bfloat16。
    """
    if isinstance(x, torch.Tensor):
        return x.detach().contiguous(), x.dtype, True
    arr = np.asarray(x)
    dtype = arr.dtype
    if _is_bf16(dtype):
        bits = np.ascontiguousarray(arr).view(np.int16)
        t = torch.from_numpy(bits).view(torch.bfloat16)
        return t.to(torch.float32), dtype, False
    np_dtype = np.dtype(dtype)
    if np_dtype not in _NP_TO_TORCH:
        raise ValueError(
            f"ThnnFusedGruCellGrad golden 仅支持 float32/float16/float64/bfloat16 输入，got {np_dtype}"
        )
    return torch.from_numpy(np.ascontiguousarray(arr)), np_dtype, False


def _cast_back(t, dtype, torch_out):
    """计算结果 → 用例 dtype 输出（F2H 单次收窄，round-to-nearest-even）。

    ``torch_out=True`` 返回 torch.Tensor（aclnn/e2e 模式）；
    否则返回 numpy.ndarray（kernel/GEIR 模式；bf16 经 uint16 位桥保真往返）。
    """
    if torch_out:
        return t.to(dtype)
    if _is_bf16(dtype):
        bits = t.to(torch.bfloat16).contiguous().view(torch.uint16)
        return bits.numpy().view(dtype)
    return t.to(_NP_TO_TORCH[np.dtype(dtype)]).contiguous().numpy()


class ThnnFusedGruCellGradTestSpec:
    """ThnnFusedGruCellGrad 测试规范（aclnn/GEIR/kernel 公式 golden）。

    golden 参数序 = 算子契约序（inputs grad_hy, storage → attr has_bias → 纯输出张量）；
    aclnn 模式按 C header 序全位置传入，尾随纯输出张量由 ``*pure_outputs`` 吸收。
    """

    def golden(grad_hy, storage, has_bias=False, *pure_outputs, **kwargs):
        """五路梯度融合反向，返回 [grad_input_gates, grad_hidden_gates, grad_hx,
        grad_input_bias, grad_hidden_bias]（顺序与 spec outputs 一致）。

        **kwargs 接收框架元信息（tensor_dtypes / shapes / soc_version 等）。
        """
        go32, out_dtype, torch_out = _to_fp32_torch(grad_hy)
        st32, _, _ = _to_fp32_torch(storage)

        # 形状合法性（spec shape_constraints；非法输入让 golden 显式报错，
        # 而非靠 torch 切片静默截断 / 广播出错值）
        if go32.dim() != 2 or st32.dim() != 2:
            raise ValueError(
                f"ThnnFusedGruCellGrad 仅支持 2D 输入，got rank "
                f"{go32.dim()}/{st32.dim()}"
            )
        if st32.shape[0] != go32.shape[0] or st32.shape[1] != 5 * go32.shape[1]:
            raise ValueError(
                f"shape_mismatch: grad_hy {tuple(go32.shape)} vs storage "
                f"{tuple(st32.shape)}（须满足 storage.shape == (B, 5H)）"
            )
        has_bias = _as_bool(has_bias)

        hsz = st32.shape[1] // 5
        go = go32[:, 0:hsz]
        r = st32[:, 0 * hsz : 1 * hsz]
        z = st32[:, 1 * hsz : 2 * hsz]
        n = st32[:, 2 * hsz : 3 * hsz]
        hx = st32[:, 3 * hsz : 4 * hsz]
        hn = st32[:, 4 * hsz : 5 * hsz]

        # 五链乘序逐字照抄 spec formula / CUDA kernel（左结合，尾序 ·(1-z)·z / ·(1-r)·r）
        gin = go * (1 - z) * (1 - n * n)
        gig = go * (hx - n) * (1 - z) * z
        grg = gin * hn * (1 - r) * r
        ghn = gin * r
        grad_hx32 = go * z

        input_gates32 = torch.cat((grg, gig, gin), dim=1)
        hidden_gates32 = torch.cat((grg, gig, ghn), dim=1)

        if has_bias:
            input_bias32 = input_gates32.sum(dim=0)
            hidden_bias32 = hidden_gates32.sum(dim=0)
        else:
            input_bias32 = torch.zeros(0, dtype=torch.float32)
            hidden_bias32 = torch.zeros(0, dtype=torch.float32)

        return [
            _cast_back(input_gates32, out_dtype, torch_out),
            _cast_back(hidden_gates32, out_dtype, torch_out),
            _cast_back(grad_hx32, out_dtype, torch_out),
            _cast_back(input_bias32, out_dtype, torch_out),
            _cast_back(hidden_bias32, out_dtype, torch_out),
        ]

    # 竞品标杆（spec reference_oracle）：由框架在独立子进程隔离执行，勿在 golden 内调用。
    third_party = {"torch": "thnn_fused_gru_cell_backward.gru_cell_backward_ref"}

    # 三方轮判据：cross_check 交叉比对 · level L0——不传 --compare 时由本声明逐输出路由。
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L0"},
        "float16": {"standard": "cross_check", "level": "L0"},
        "bfloat16": {"standard": "cross_check", "level": "L0"},
    }


def gru_cell_backward_ref(
    gradHy=None, storage=None, hasBias=None, grad_hy=None, has_bias=None, **kwargs
):
    """公式轮竞品标杆：名字归一后委托 aten CUDA 融合反向 kernel。

    aclnn 通路按 C header 名（gradHy/storage/hasBias）绑定，kernel/GEIR 通路按
    IR 名（grad_hy/storage/has_bias）绑定——两套名都收；**kwargs 吞掉框架注入
    的 input_formats 等伪属性。
    """
    grad = gradHy if gradHy is not None else grad_hy
    bias = hasBias if hasBias is not None else has_bias
    if bias is None:
        bias = has_bias if has_bias is not None else False
    if grad is None or storage is None:
        raise ValueError(
            f"thnn_fused_gru_cell_backward: missing inputs gradHy/grad_hy={grad} storage={storage}"
        )
    if isinstance(bias, str):
        bias = bias.strip().lower() in ("true", "1", "yes")
    out = torch.ops.aten._thnn_fused_gru_cell_backward(
        grad, workspace=storage, has_bias=bool(bias)
    )
    if not bool(bias):
        # 表示对齐：竞品 aten 对 has_bias=false 的两路 bias 输出返回 undefined（None）；
        # 按本算子 (0,) 空形态契约对齐三方空表示，使 cross_check 的空张量比对短路正常成立。
        empty = torch.zeros(0, dtype=grad.dtype, device=grad.device)
        out = (
            out[0],
            out[1],
            out[2],
            empty,
            torch.zeros(0, dtype=grad.dtype, device=grad.device),
        )
    return out


def _domain_dtype(grad_hy, kwargs):
    """CPU golden 计算域：优先取框架声明的原始 dtype（promote 前），
    否则按收到的 dtype 判断。设计：fp16/bf16→fp32、fp32→fp64；TTK Promote
    已抬档的 fp64 输入保持 fp64（避免 _PROMOTE 缺 float64 键时回落 fp32）。"""
    src = None
    dts = kwargs.get("tensor_dtypes")
    if dts:
        try:
            vals = list(dts.values()) if isinstance(dts, dict) else list(dts)
            if vals:
                src = str(vals[-1]).replace("torch.", "")
        except (TypeError, ValueError):
            src = None
    if src is None:
        src = str(grad_hy.dtype).replace("torch.", "")
    target = _PROMOTE.get(src)
    if target is not None:
        return target
    return grad_hy.dtype if grad_hy.is_floating_point() else torch.float32


def _install_dynamo_stub():
    """dynamo 懒导入段错误防护（服务器 fork 出且已初始化 CUDA 的子进程）。

    torch 2.14 将 gru_cell 等垂直前端注册为 torch.library custom op，其
    python kernel 被 @_disable_dynamo 装饰，dispatch mode 路径首调用会
    import torch._dynamo（连带 triton）——该导入在 xpu_server 的 fork
    子进程内段错误。预置最小桩（disable(fn)→fn，与真装饰器直调语义等价），
    懒导入命中 sys.modules 即不触磁盘导入。
    """
    if "torch._dynamo" in sys.modules:
        return
    stub = types.ModuleType("torch._dynamo")
    stub.disable = lambda fn, *a, **k: fn
    stub.is_available = lambda: False
    sys.modules["torch._dynamo"] = stub


def _cell_forward(input, hx, weight_ih, weight_hh, bias_ih=None, bias_hh=None):
    """torch.nn.GRUCell 复合前向（零 torch._VF 直调）。

    参数以同一对象直接挂载到模块 ``_parameters``，保持 ws 捕获/反向替换按
    对象同一性匹配的语义。
    """
    _install_dynamo_stub()
    hidden = hx.shape[-1]
    has_bias = bias_ih is not None and bias_ih.numel() > 0
    cell = torch.nn.GRUCell(hidden, hidden, bias=has_bias)
    cell._parameters["weight_ih"] = weight_ih
    cell._parameters["weight_hh"] = weight_hh
    if has_bias:
        cell._parameters["bias_ih"] = bias_ih
        cell._parameters["bias_hh"] = bias_hh
    return cell(input, hx)


def _capture_ws(input, hx, weight_ih, weight_hh, bias_ih, bias_hh):
    """跑一遍 CPU 复合前向，拦截小算子，抓真实 workspace 五段（零重算）。"""
    _install_dynamo_stub()
    if hx.shape[-1] == 0:
        # H=0：链路张量全空（split 用 unsafe_split_with_sizes 且空视图
        # ptr/offset 退化相同，无法按位识别），ws 为 (B, 0) 纯形状
        return hx.new_empty((hx.shape[0], 0))
    st = {}

    class _WsCapture(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            name = str(func)
            if not (args and isinstance(args[0], torch.Tensor)):
                return out
            # 中间张量跨算子会重新包 Python 对象（is 不稳），视图一律用
            # data_ptr 匹配；复合链把 r/z 原地写进 gh 的 r/z 腿视图。
            if name.startswith("aten.t."):
                if args[0] is weight_hh:
                    st["wt_hh"] = out
            elif name.startswith("aten.addmm.") or name.startswith("aten.mm."):
                if any(
                    a is st.get("wt_hh") for a in args if isinstance(a, torch.Tensor)
                ):
                    st["gh"] = out
            elif name.startswith("aten.unsafe_split."):
                if args[0] is st.get("gh"):
                    st["gh_views"] = out
                    # gh_n 视图随后被 mul_ 原地改写，必须在改写前克隆
                    st["gh_n"] = out[2].clone()
            elif name.startswith("aten.sigmoid_."):
                views = st.get("gh_views")
                if views is not None:
                    # 空张量 data_ptr 同为 0，须加 storage_offset 区分腿
                    key = (args[0].data_ptr(), args[0].storage_offset())
                    if key == (views[0].data_ptr(), views[0].storage_offset()):
                        st["r"] = out.clone()
                    elif key == (views[1].data_ptr(), views[1].storage_offset()):
                        st["z"] = out.clone()
            elif name.startswith("aten.tanh_."):
                st["n"] = out.clone()
            return out

    with torch.no_grad(), _WsCapture():
        _cell_forward(input, hx, weight_ih, weight_hh, bias_ih, bias_hh)
    missing = [k for k in ("r", "z", "n", "gh_n") if k not in st]
    if missing:
        raise RuntimeError(f"ws 拦截失败（CPU 复合链算子序列与预期不符）: 缺 {missing}")
    return torch.cat((st["r"], st["z"], st["n"], hx, st["gh_n"]), dim=1)


class _BackwardCapture(TorchDispatchMode):
    """抓 CPU 复合前向里反向真正保存的五段：r/z/n/gh_n/sub(=hx-n)。

    第 10 个保存张量是 hx-n（hy = z*(hx-n)+n 的 sub 结果），不是 1-z；
    1-z 由反向用 z 现算。r/z 在 gh 或 gi 视图上原地 sigmoid_，两腿都认。
    """

    def __init__(self, weight_ih, weight_hh):
        self._w_ih = weight_ih
        self._w_hh = weight_hh
        self.p = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = str(func)
        if not (args and isinstance(args[0], torch.Tensor)):
            return out
        if name.startswith("aten.t."):
            if args[0] is self._w_hh:
                self.p["wt_hh"] = out
            elif args[0] is self._w_ih:
                self.p["wt_ih"] = out
        elif name.startswith(("aten.addmm.", "aten.mm.")):
            ts = [a for a in args if isinstance(a, torch.Tensor)]
            if any(a is self.p.get("wt_hh") for a in ts):
                self.p["gh"] = out
            elif any(a is self.p.get("wt_ih") for a in ts):
                self.p["gi"] = out
        elif name.startswith("aten.unsafe_split."):
            if args[0] is self.p.get("gh"):
                self.p["gh_views"] = out
                self.p["gh_n"] = out[2].clone()
            elif args[0] is self.p.get("gi"):
                self.p["gi_views"] = out
        elif name.startswith("aten.sigmoid_."):
            key = (args[0].data_ptr(), args[0].storage_offset())
            for buf in ("gh_views", "gi_views"):
                views = self.p.get(buf)
                if views is None:
                    continue
                if key == (views[0].data_ptr(), views[0].storage_offset()):
                    self.p["r"] = out.clone()
                elif key == (views[1].data_ptr(), views[1].storage_offset()):
                    self.p["z"] = out.clone()
        elif name.startswith("aten.tanh_."):
            self.p["n"] = out.clone()
        elif name.startswith("aten.sub."):
            self.p["sub"] = out.clone()
        return out


def _cpu_inject_grads(
    input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias, calc_dt
):
    """CPU 侧 ws 注入：CPU fp32 前向 ws 五段替换进 calc_dt 域 autograd 反向。"""

    def f32(t):
        return t.detach().to("cpu").float()

    ws = _capture_ws(
        f32(input),
        f32(hx),
        f32(weight_ih),
        f32(weight_hh),
        f32(bias_ih) if has_bias else None,
        f32(bias_hh) if has_bias else None,
    )
    B, H = hx.shape[0], hx.shape[-1]
    w = ws.to(calc_dt)
    r = w[:, 0:H].clone()
    z = w[:, H : 2 * H].clone()
    n = w[:, 2 * H : 3 * H].clone()
    ghn = w[:, 4 * H : 5 * H].clone()
    hxmn = w[:, 3 * H : 4 * H].clone() - n
    go = f32(grad_hy).to(calc_dt)
    leaf = [
        f32(t).to(calc_dt).requires_grad_(True)
        for t in (input, hx, weight_ih, weight_hh)
    ]
    if has_bias:
        leaf += [
            f32(bias_ih).to(calc_dt).requires_grad_(True),
            f32(bias_hh).to(calc_dt).requires_grad_(True),
        ]
    cap = _BackwardCapture(leaf[2], leaf[3])
    parts = {}

    def _unpack(t):
        v = t.detach()
        if v.dtype == calc_dt and v.shape == (B, H):
            for key, repl in (
                ("r", r),
                ("z", z),
                ("n", n),
                ("gh_n", ghn),
                ("sub", hxmn),
            ):
                if key in parts and torch.equal(v, parts[key]):
                    return repl
        return t

    with (
        torch.enable_grad(),
        cap,
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, _unpack),
    ):
        y = _cell_forward(*leaf)
        parts.update(cap.p)
        if H > 0:
            missing = [k for k in ("r", "z", "n", "gh_n", "sub") if k not in parts]
            if missing:
                raise RuntimeError(
                    f"CPU ws 注入抓取失败（前向保存序与预期不符）: 缺 {missing}"
                )
        grads = torch.autograd.grad(y, leaf, go)
    return tuple(g.detach().to(calc_dt) for g in grads)


def _cpu_chain_grads(
    input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias
):
    """设备输入为 CPU 时直接走 _golden（共享 ws 参考链）。"""
    return _golden(
        input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias=has_bias
    )


def _device_chain_grads(
    input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias, dev
):
    """CPU 前向 ws 经 saved_tensors_hooks 替换进设备反向（两腿输入完全一致）。"""

    def cpu(t):
        return t.detach().to("cpu")

    ws_dev = _capture_ws(
        cpu(input),
        cpu(hx),
        cpu(weight_ih),
        cpu(weight_hh),
        cpu(bias_ih) if has_bias else None,
        cpu(bias_hh) if has_bias else None,
    ).to(dev)
    target = (hx.shape[0], 5 * hx.shape[1])

    def _unpack(t):
        if t.shape == target:
            return ws_dev
        return t

    leaf = [
        t.detach().clone().requires_grad_(True)
        for t in (input, hx, weight_ih, weight_hh)
    ]
    if has_bias:
        leaf += [
            bias_ih.detach().clone().requires_grad_(True),
            bias_hh.detach().clone().requires_grad_(True),
        ]
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, _unpack):
        y = _cell_forward(*leaf)
        grads = torch.autograd.grad(y, leaf, grad_hy)
    return tuple(g.detach() for g in grads)


def _golden(
    input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias=None, **kwargs
):
    """CPU 参考真值：CPU fp32 前向 ws 注入 CPU autograd 反向（非手写公式）。

    与设备腿同款：CPU 复合反向保存多个算子级张量，saved_tensors_hooks 把其中
    前向派生的 r/z/n/gh_n/hx-n 替换为 ws 值后 autograd.grad 一次出梯度；
    升精度域由 _domain_dtype 决定（fp16/bf16→fp32、fp32→fp64）。"""
    has_bias = bool(
        (bias_ih is not None and bias_ih.numel() > 0)
        or (bias_hh is not None and bias_hh.numel() > 0)
    )
    calc_dt = _domain_dtype(grad_hy, kwargs)
    return _cpu_inject_grads(
        input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias, calc_dt
    )


def gru_cell_backward(
    input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias=None, **kwargs
):
    """E2E 统一入口：CPU=golden（升精度）；NPU/CUDA=CPU 前向 ws 注入设备反向。

    返回（has_bias=True）: (dx, dhx, dw_ih, dw_hh, db_ih, db_hh) 6 路；
         （has_bias=False）: (dx, dhx, dw_ih, dw_hh) 4 路。
    """
    has_bias = bool(
        (bias_ih is not None and bias_ih.numel() > 0)
        or (bias_hh is not None and bias_hh.numel() > 0)
    )
    dev = weight_ih.device

    def to_dev(t):
        return t.detach().to(dev)

    if dev.type == "cpu":
        return _cpu_chain_grads(
            input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias
        )
    grads = _device_chain_grads(
        to_dev(input),
        to_dev(hx),
        to_dev(weight_ih),
        to_dev(weight_hh),
        to_dev(bias_ih) if has_bias else None,
        to_dev(bias_hh) if has_bias else None,
        to_dev(grad_hy),
        has_bias,
        dev,
    )
    return tuple(g.detach().cpu() for g in grads)


class ThnnGruCellBackwardE2ESpec:
    """E2E 测试规范（CPU 前向 ws 注入设备反向；cross_check L0）。"""

    golden = staticmethod(_golden)

    # 三方竞品标杆 = 同一 ws 注入实现在 GPU 上执行（字符串声明）。
    third_party = {"torch": "thnn_fused_gru_cell_backward.gru_cell_backward"}

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L0"},
        "float16": {"standard": "cross_check", "level": "L0"},
        "bfloat16": {"standard": "cross_check", "level": "L0"},
    }
