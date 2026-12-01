#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""thnn_gru_bwd_e2e — ThnnFusedGruCellGrad E2E 三方比对包装（CPU 前向结果喂设备反向版，2026-11-19 用户裁定设计）。

三腿结构：

    CPU golden: cpu.gru_cell + cpu.backward（复合链，零拼接、零 aten）
    设备腿:     cpu.gru_cell 前向（TorchDispatchMode 拦下 workspace 五段
                ——"CPU 的正向结果"）→ 设备上跑同构 gru_cell 前向搭反向图
                （脚手架，hy 不参与比对）→ saved_tensors_hooks 在 backward
                取保存张量处把 (B,5H) 的 workspace 替换为 CPU 前向那份 →
                autograd.grad 一次调用，反向全部在设备内部组装执行
                （linear 腿 matmul + 融合反向 kernel + bias 归约，零 CPU
                计算）；融合算子经 aten 注册路由到被测/竞品 kernel。

两设备腿的融合反向输入 (go, ws) 为同一份 CPU 前向值 → gg0/gg1/ghx 逐位
一致（C3 实证）→ 消零地形共享，cross_check 比值稳定。workspace 按唯一
形状 (B,5H) 识别（链路其余保存张量均无此形状；H=0 时全空张量等价替换）。

上层接口统一 torch._VF.gru_cell（= nn.GRUCell 同款入口，零 aten 直调，
用户裁定 2026-11-28 对齐 v7 设计）；各设备 backward 全链路均为本设备
自己的实现。

返回（has_bias=True）: (dx, dhx, dw_ih, dw_hh, db_ih, db_hh) 6 路；
     （has_bias=False）: (dx, dhx, dw_ih, dw_hh) 4 路。
"""

import sys
import types

import torch
from torch.utils._python_dispatch import TorchDispatchMode

__spec__ = {"thnn_gru_bwd_e2e.gru_cell_backward": "ThnnGruCellBwdE2ETestSpec"}


def _install_dynamo_stub():
    """dynamo 懒导入段错误防护（服务器 fork 出且已初始化 CUDA 的子进程）。

    torch 2.14 将 gru_cell 等垂直前端注册为 torch.library custom op，其
    python kernel 被 @_disable_dynamo 装饰，dispatch mode 路径首调用会
    import torch._dynamo（连带 triton）——该导入在 xpu_server 的 fork 子
    进程内段错误。预置最小桩（disable(fn)→fn，与真装饰器直调语义等价），
    懒导入命中 sys.modules 即不触磁盘导入。e2e 进程内无其他 dynamo
    消费者；真 dynamo 已加载的环境不动原模块。
    """
    if "torch._dynamo" in sys.modules:
        return
    stub = types.ModuleType("torch._dynamo")
    stub.disable = lambda fn, *a, **k: fn
    stub.is_available = lambda: False
    sys.modules["torch._dynamo"] = stub


def _capture_ws(input, hx, weight_ih, weight_hh, bias_ih, bias_hh):
    """跑一遍 CPU 复合前向，拦截小算子，抓真实 workspace 五段（零重算）。"""
    _install_dynamo_stub()
    if hx.shape[-1] == 0:
        # H=0：链路张量全空（split 用 unsafe_split_with_sizes 且空视图
        # ptr/offset 退化相同，无法按位识别），ws 为 (B, 0) 纯形状
        return hx.new_empty((hx.shape[0], 0))
    st = {}

    class _Cap(TorchDispatchMode):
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

    with torch.no_grad(), _Cap():
        if bias_ih is not None and bias_ih.numel() > 0:
            torch._VF.gru_cell(input, hx, weight_ih, weight_hh, bias_ih, bias_hh)
        else:
            torch._VF.gru_cell(input, hx, weight_ih, weight_hh)
    missing = [k for k in ("r", "z", "n", "gh_n") if k not in st]
    if missing:
        raise RuntimeError(f"ws 拦截失败（CPU 复合链算子序列与预期不符）: 缺 {missing}")
    return torch.cat((st["r"], st["z"], st["n"], hx, st["gh_n"]), dim=1)


def _cpu_chain_grads(
    input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias
):
    """CPU golden：真 nn 层链路（GRUCell 前向 + autograd 反向）。"""
    leaf = [
        t.detach().clone().requires_grad_(True)
        for t in (input, hx, weight_ih, weight_hh)
    ]
    if has_bias:
        leaf += [
            bias_ih.detach().clone().requires_grad_(True),
            bias_hh.detach().clone().requires_grad_(True),
        ]
    y = torch._VF.gru_cell(*leaf)
    grads = torch.autograd.grad(y, leaf, grad_hy)
    return tuple(g.detach() for g in grads)


def _device_chain_grads(
    input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias, dev
):
    """cpu.gru_cell + 设备 backward：CPU 前向 ws 经 saved_tensors_hooks 替换进设备反向。"""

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
        y = torch._VF.gru_cell(*leaf)
        grads = torch.autograd.grad(y, leaf, grad_hy)
    return tuple(g.detach() for g in grads)


def gru_cell_backward(
    input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias=None, **kwargs
):
    """E2E 统一入口：CPU=golden；NPU/CUDA=CPU 前向结果喂设备整链反向。"""
    has_bias = bool(
        (bias_ih is not None and bias_ih.numel() > 0)
        or (bias_hh is not None and bias_hh.numel() > 0)
    )
    dev = weight_ih.device

    def to_dev(t):
        return t.detach().to(dev)

    args = (
        to_dev(input),
        to_dev(hx),
        to_dev(weight_ih),
        to_dev(weight_hh),
        to_dev(bias_ih) if has_bias else None,
        to_dev(bias_hh) if has_bias else None,
        to_dev(grad_hy),
        has_bias,
    )
    if dev.type == "cpu":
        grads = _cpu_chain_grads(*args)
    else:
        grads = _device_chain_grads(*args, dev)
    return tuple(g.detach().cpu() for g in grads)


def _golden(
    input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias=None, **kwargs
):
    """CPU 参考真值：真 nn 层链路（GRUCell + autograd）。"""
    return gru_cell_backward(
        input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias=has_bias
    )


class ThnnGruCellBwdE2ETestSpec:
    """E2E 测试规范（CPU 前向结果喂设备反向版；cross_check L2）。"""

    golden = staticmethod(_golden)

    # 三方竞品标杆 = 同一设计在 GPU 上执行（字符串声明）。
    third_party = {"torch": "thnn_gru_bwd_e2e.gru_cell_backward"}

    # 精度标准：torch 接口通路 cross_check L2（用户裁定不降档）。
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L2"},
        "float16": {"standard": "cross_check", "level": "L2"},
        "bfloat16": {"standard": "cross_check", "level": "L2"},
    }
