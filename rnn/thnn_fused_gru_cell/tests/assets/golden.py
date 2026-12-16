#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# 本文件与算子交付包中的同名 golden 插件保持一致（spec.yaml math_semantics oracle）；
# 两处同步修改，勿单侧变更。E2E 的 api_name 前缀随本文件名变化（本文件为 golden.gru_cell）。
"""thnn_fused_gru_cell — TTK TestSpec（golden 参考实现，服务 kernel / GEIR / aclnn / E2E 四种模式）。

语义真值：docs/thnn_fused_gru_cell/spec.yaml ``math_semantics``（对标竞品 oracle
``torch.ops.aten._thnn_fused_gru_cell``，即 PyTorch CUDA kernel gru_cell_forward 的
逐步骤形式）。本文件不 import / 不复用被测算子工程（op_host / op_kernel / op_graph）
的任何产物。

参考实现：torch CPU 小算子（neg / exp / add / mul / rdiv / tanh / cat / zeros）拼接
直译 spec 公式，输入为门控预激活；numpy 仅在 kernel / GEIR 模式承担
numpy.ndarray <-> torch 的数据摆渡（含 ml_dtypes/en_dtypes 扩展 bfloat16 的位桥），
不做任何数学计算。

运行依赖：四种模式的参考计算都使用 torch，执行环境须安装 torch。

E2E 模式：上层接口 ``torch.nn.GRUCell``，输入为 x + 权重 (w_ih/w_hh) + bias，而非门控
预激活。NPU 被测腿的 api_name 为 ``golden.gru_cell``（本文件里的包装函数：TTK 的调用
契约是函数加张量，不能直接写类），GPU 三方腿 ``gru_cell_gpu`` 与 CPU 参考真值
``ThnnGruCellE2ETestSpec.golden`` 都构造 nn.GRUCell 并 forward；详见文件末尾
「E2E（上层接口 nn.GRUCell）参考实现」一节。E2E 模式执行时需把本文件所在目录加入
PYTHONPATH（TTK 按 __import__ 解析 api_name）。

数学语义（门序 [r, z, n]，bias (3H,) 沿 batch 维广播；门控 (B,3H)、隐状态 (B,H)）：

    rg = 1 / (1 + exp(-(gi_r + gh_r + b1_r + b2_r)))     # 重置门（r/z 段两路 bias 直接相加）
    zg = 1 / (1 + exp(-(gi_z + gh_z + b1_z + b2_z)))     # 更新门
    ng = tanh(gi_n + b1_n + rg * (gh_n + b2_n))          # b1_n 在 reset 乘法外、b2_n 在乘法内
    hy = ng + zg * (hx - ng)                             # 增量形式（对齐 aten 求值形式，
                                                         #   非 (1-z)*n + z*hx 合并形式）
    workspace = [rg | zg | ng | hx | gh_n+b2_n]          # (B, 5H) 五段布局

dtype 语义（spec dtype_policy：same_as_first_input + accumulator_dtype: float32）：

    float32  → fp32 直算；
    float16 / bfloat16 → .to(float32) 位桥保真精确提升（无舍入），fp32 计算，终态
    .to(原 dtype) 单次 round-to-nearest-even 舍回（对齐 aten acc_type<scalar_t,
    is_cuda=true>）。TTK Promote（cross_check 采集）送达的 fp64 提升输入按
    fp64 直算。

框架按位置传参，各模式的入参（可选 bias 缺位 ≡ 全零 bias，spec shape_constraints）：

    kernel / GEIR（numpy.ndarray）：按 op def.cpp 的顺序 input_gates, hidden_gates,
        hx, input_bias, hidden_bias；
    aclnn（torch.Tensor）：输入顺序同 aclnnThnnFusedGruCellGetWorkspaceSize——同上
        5 个输入，传设备侧 torch.Tensor（仅经 .detach().cpu() 搬运到 CPU），末尾另有
        两个输出占位 hyOut / workspaceOut（忽略，返回新张量）；
    E2E（``golden.gru_cell``）：(input, hx, weight_ih, weight_hh, bias_ih=None,
        bias_hh=None)。
    返回 [hy, workspace]（numpy 路径为 numpy.ndarray，torch 路径为 CPU torch.Tensor）。

竞品标杆（reference_oracle）只经 third_party 属性声明，由 TTK 在独立子进程 / 远端 XPU
隔离执行——golden 进程内绝不调用竞品 API（aclnn 进程已初始化 aclrt，同进程调用竞品
oracle 会 SIGSEGV）。

tolerance：浮点输出 → cross_check（level L0）。实测行为（2026-11-11 上板实证）：远程
XPU（第三方服务）不可用时 TTK **不会回退**到 golden 直比，逐例记 GOLDEN_FAILURE
（比对未完成，非数值缺陷）；因此精度判定要求 XPU 三方可用，无 XPU 环境的运行只作
观察，不计入精度判定。

实现约束：小算子路径显式采用 1/(1+exp(-x)) 而非 torch.sigmoid，逐行对齐 aten fused
kernel 的求值形式（NaN/Inf 传播与 ULP 行为一致性优先）。
"""

import numpy as np
import torch

__spec__ = {
    # kernel / GEIR 模式：CSV op_name（snake_case，REG_OP 名）
    "thnn_fused_gru_cell": "ThnnFusedGruCellTestSpec",
    # aclnn 模式：CSV api_name（驼峰，aclnn<OpType>）
    "aclnnThnnFusedGruCell": "ThnnFusedGruCellTestSpec",
    # E2E 模式：CSV api_name = 本文件的模块名.函数名（TTK 按 __import__ 解析，执行时
    # 须把本文件所在目录加入 PYTHONPATH）
    "golden.gru_cell": "ThnnGruCellE2ETestSpec",
}


# --------------------------- 数学核心（torch 小算子直译 spec 公式） ---------------------------


def _gru_cell_reference(ig, hg, hx, b1, b2):
    """计算域内逐行直译 spec.yaml math_semantics.formula（对齐 aten gru_cell_forward）。

    ig/hg: (B, 3H)；hx: (B, H)；b1/b2: (3H,)——均为同一计算域 dtype 的 torch CPU 张量。
    全部由 torch 小算子拼接（neg/exp/add/mul/rdiv/tanh/cat），无 numpy 参与。
    返回 (hy (B,H), workspace (B,5H))。
    """
    H = hx.shape[-1]
    # 门控预激活统一视为 2-D (B,3H)（合法 rank-2 输入为恒等变换；顺带规整视图 stride；
    # H=0（spec 合法退化维）时 -1 无法唯一推断，显式按首维 B 重排）
    ig = ig.reshape(ig.shape[0], 3 * H)
    hg = hg.reshape(hg.shape[0], 3 * H)
    hx = hx.reshape(ig.shape[0], H)
    # 沿最后一维按门序 [r, z, n] 三等分；bias 同步分段（(3H,) → 三段 (H,)，沿 batch 维广播）
    gi_r, gi_z, gi_n = ig[:, 0:H], ig[:, H : 2 * H], ig[:, 2 * H : 3 * H]
    gh_r, gh_z, gh_n = hg[:, 0:H], hg[:, H : 2 * H], hg[:, 2 * H : 3 * H]
    b1_r, b1_z, b1_n = b1[0:H], b1[H : 2 * H], b1[2 * H : 3 * H]
    b2_r, b2_z, b2_n = b2[0:H], b2[H : 2 * H], b2[2 * H : 3 * H]
    # 重置门 / 更新门：显式 1/(1+exp(-x)) 拼接（左结合 ((gi+gh)+b1)+b2；sigmoid 饱和：
    # +inf→1、-inf→0、NaN 传播；与 aten fused kernel 求值形式一致）
    rg = 1.0 / (1.0 + torch.exp(-(gi_r + gh_r + b1_r + b2_r)))
    zg = 1.0 / (1.0 + torch.exp(-(gi_z + gh_z + b1_z + b2_z)))
    # 新门：input_bias 的 n 段（b1_n）在 reset 乘法外，hidden_bias 的 n 段（b2_n）在乘法内
    ng = torch.tanh(gi_n + b1_n + rg * (gh_n + b2_n))
    # 新隐状态：增量形式（spec 红线：不可改写为 (1-z)*n + z*hx 合并形式）
    hy = ng + zg * (hx - ng)
    # 反向复用 workspace：五段布局 [rg | zg | ng | hx | gh_n+b2_n]，(B, 5H)
    ws = torch.cat([rg, zg, ng, hx, gh_n + b2_n], dim=-1)
    return hy, ws


def _compute_torch(ig, hg, hx, b1, b2, in_dtype):
    """torch 计算入口：按 in_dtype 选择计算域，终态单次 RNE 舍回。返回 (hy, ws)。

    计算域：float64 直算（TTK Promote 提升送达的输入）；float32 直算；
    float16/bfloat16 → fp32 中间精度（.to(fp32) 位桥保真精确提升，终态 .to(原
    dtype) 单次 RNE 舍回）。in_dtype 显式传入：kernel / GEIR 模式 numpy 侧
    ml_dtypes/en_dtypes 扩展 bf16 经位桥后，无法从 torch 张量反查原始 dtype。
    """
    dom = torch.float64 if in_dtype == torch.float64 else torch.float32
    igf = ig.to(dom)
    hgf = hg.to(dom)
    hxf = hx.to(dom)
    three_h = igf.shape[-1]
    # 可选 bias 缺位（None）≡ 全零（aclnn 空指针路径）；补零跟随输入的 dtype 与设备，
    # 不依赖进程的默认设备
    b1f = b1.to(dom).reshape(-1) if b1 is not None else igf.new_zeros(three_h)
    b2f = b2.to(dom).reshape(-1) if b2 is not None else igf.new_zeros(three_h)
    hy, ws = _gru_cell_reference(igf, hgf, hxf, b1f, b2f)
    # 终态舍回：fp16/bf16 单次 RNE（.to 即 RNE，与 aten 位级一致）；
    # fp32/fp64 为 no-op
    return hy.to(in_dtype), ws.to(in_dtype)


# ------------------- kernel / GEIR 数据摆渡（numpy ↔ torch；纯搬运，非计算） -------------------


def _np_dtype_to_torch(dt):
    """numpy dtype → torch dtype（dtype 派发锚点映射；bf16 为 ml_dtypes/en_dtypes 扩展）。"""
    if dt == np.float16:
        return torch.float16
    if dt == np.float32:
        return torch.float32
    if dt == np.float64:
        return torch.float64
    if dt.name == "bfloat16":
        return torch.bfloat16
    raise TypeError(f"thnn_fused_gru_cell golden: unsupported numpy dtype {dt!r}")


def _np_to_dom_torch(arr, in_dtype):
    """numpy.ndarray → 计算域 torch CPU 张量（kernel / GEIR 模式入向摆渡）。

    np.asarray(dtype=...) 即位桥：fp16/bf16 → fp32 精确提升（无舍入），fp32/fp64
    恒等直通；ml_dtypes/en_dtypes 扩展 bf16 亦经此路径（torch.from_numpy 不识别
    扩展 bf16，astype fp32 是实测过的精确位桥）。
    """
    if arr is None:
        return None
    dom_np = np.float64 if in_dtype == torch.float64 else np.float32
    return torch.from_numpy(np.ascontiguousarray(np.asarray(arr, dtype=dom_np)))


def _torch_to_np(t, np_dtype):
    """torch CPU 张量 → numpy.ndarray（kernel / GEIR 模式出向摆渡，dtype 回到原始输入 dtype）。

    bfloat16：.numpy() 不支持 → .to(float32) 精确提升（值已 bf16 可表示）后
    astype 回扩展 bf16（恒等往返，无二次舍入）；fp16/fp32/fp64 直通。
    """
    if t.dtype == torch.bfloat16:
        return t.detach().to(torch.float32).numpy().astype(np_dtype)
    return t.detach().numpy()


def _to_cpu(t):
    """torch.Tensor → CPU（aclnn 入向摆渡：设备侧仅数据搬运，非计算）。"""
    return None if t is None else t.detach().cpu()


def _golden_numpy(ig, hg, hx, b1, b2):
    """kernel / GEIR 模式：numpy 输入 → 位桥进 torch 计算域 → CPU torch 计算 → numpy 输出。

    TTK 的 kernel / GEIR 通路传给 golden 的是 numpy.ndarray，并要求 golden 返回 numpy.ndarray，
    所以本入口必须保留。numpy 在这里只做数据搬运（含扩展 bfloat16 的位桥），
    数学计算与 aclnn 路径共用 _compute_torch，两条路径的结果逐位一致。
    """
    in_np = (
        ig.dtype
    )  # dtype 派发锚点 = input_gates（spec dtype_policy.same_as_first_input）
    in_dtype = _np_dtype_to_torch(in_np)
    hy, ws = _compute_torch(
        _np_to_dom_torch(ig, in_dtype),
        _np_to_dom_torch(hg, in_dtype),
        _np_to_dom_torch(hx, in_dtype),
        _np_to_dom_torch(b1, in_dtype),
        _np_to_dom_torch(b2, in_dtype),
        in_dtype,
    )
    return [_torch_to_np(hy, in_np), _torch_to_np(ws, in_np)]


def _golden_torch(ig_t, hg_t, hx_t, b1_t, b2_t):
    """aclnn（门控输入）：torch 输入 → CPU 参考计算 → CPU torch 输出（dtype 保持输入
    dtype）。aclnn 输入在设备侧，仅经 .detach().cpu() 数据搬运。
    """
    in_dtype = ig_t.dtype  # 派发锚点：inputGates
    hy, ws = _compute_torch(
        _to_cpu(ig_t),
        _to_cpu(hg_t),
        _to_cpu(hx_t),
        _to_cpu(b1_t),
        _to_cpu(b2_t),
        in_dtype,
    )
    return [hy, ws]


class ThnnFusedGruCellTestSpec:
    """thnn_fused_gru_cell 测试规范（kernel / GEIR / aclnn 三种模式；数学全 torch）。"""

    def golden(
        input_gates,
        hidden_gates,
        hx,
        input_bias=None,
        hidden_bias=None,
        hy_out=None,
        workspace_out=None,
        **kwargs,
    ):
        """CPU 参考真值（框架按位置传张量，函数形式不做按名绑定）。

        kernel / GEIR：def.cpp 输入序 5 个 numpy 输入（可选 bias 缺位 None）；
        aclnn：C 头文件张量序 5 个 torch 输入 + hyOut/workspaceOut 输出占位（忽略）。
        返回 [hy, workspace]（numpy 路径为 numpy.ndarray，torch 路径为 CPU torch.Tensor）。
        **kwargs 吸收框架元信息（input_dtypes / tensor_dtypes / short_soc_version 等）。
        """
        if isinstance(input_gates, torch.Tensor):
            return _golden_torch(input_gates, hidden_gates, hx, input_bias, hidden_bias)
        # 非 torch 张量即 kernel / GEIR 通路：TTK 传入和接收的都是 numpy 数组
        return _golden_numpy(input_gates, hidden_gates, hx, input_bias, hidden_bias)

    # 竞品标杆（门控输入路径：framework torch / api aten::_thnn_fused_gru_cell）。
    # 仅声明，由 TTK 在独立子进程 / 远端 XPU 隔离执行；golden 进程内不调用该 API。
    third_party = {"torch": "torch.ops.aten._thnn_fused_gru_cell"}

    # 浮点输出 → cross_check；依赖 XPU 三方可用，见模块 docstring 的 tolerance 一段。
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L0"},
        "float16": {"standard": "cross_check", "level": "L0"},
        "bfloat16": {"standard": "cross_check", "level": "L0"},
    }


# --------------------- E2E（上层接口 nn.GRUCell）参考实现 ---------------------
# 三个函数共用同一 PyTorch 上层接口 torch.nn.GRUCell，只是各自跑在不同设备上：
#   gru_cell  —— E2E 被测腿（NPU）：api_name = golden.gru_cell
#   gru_cell_gpu  —— E2E 三方腿（GPU）：ThnnGruCellE2ETestSpec.third_party["torch"]
#   golden        —— 参考真值（CPU）：ThnnGruCellE2ETestSpec.golden


def _check_e2e_shapes(input, hx, weight_ih, weight_hh, bias_ih, bias_hh):
    """E2E 三条腿共用的入参形状校验，不通过时抛 ValueError。

    copy_ 允许广播，形状不符的权重或 bias 会被静默扩展（例如单行 weight_ih 会被复制到
    全部三个门），三条腿因此可能对错误的入参得到一致结果。这里按 input 的输入宽度 I 和
    hx 的隐藏宽度 H 严格要求 weight_ih 为 (3H, I)、weight_hh 为 (3H, H)、给出的 bias 为 (3H,)。
    """
    if input.dim() != hx.dim() or input.dim() not in (1, 2):
        raise ValueError(
            f"thnn_fused_gru_cell golden: input/hx must both be 1-D or 2-D, "
            f"got {tuple(input.shape)} / {tuple(hx.shape)}"
        )
    if input.dim() == 2 and input.shape[0] != hx.shape[0]:
        raise ValueError(
            f"thnn_fused_gru_cell golden: batch size mismatch, input {input.shape[0]} vs hx {hx.shape[0]}"
        )
    hidden_size = hx.shape[-1]
    for name, want, got in (
        ("weight_ih", (3 * hidden_size, input.shape[-1]), tuple(weight_ih.shape)),
        ("weight_hh", (3 * hidden_size, hidden_size), tuple(weight_hh.shape)),
        (
            "bias_ih",
            (3 * hidden_size,),
            None if bias_ih is None else tuple(bias_ih.shape),
        ),
        (
            "bias_hh",
            (3 * hidden_size,),
            None if bias_hh is None else tuple(bias_hh.shape),
        ),
    ):
        if got is not None and got != want:
            raise ValueError(
                f"thnn_fused_gru_cell golden: {name} must be {want}, got {got}"
            )


def gru_cell(input, hx, weight_ih, weight_hh, bias_ih=None, bias_hh=None):
    """E2E 被测侧（NPU）包装：走 torch.nn.GRUCell 官方接口，返回 hy。

    TTK framework_api（E2E）按 api_name 解析可调用对象后直接调用；nn.GRUCell 是类
    （调用它只会构造模块、不跑 forward），因此以本函数作为 E2E api_name：
        api_name = "golden.gru_cell"
    张量在 npu 设备上时，aten::gru_cell 派发给 torch_npu 的 PrivateUse1 kernel →
    aten::_thnn_fused_gru_cell（被测算子）。
    """
    _check_e2e_shapes(input, hx, weight_ih, weight_hh, bias_ih, bias_hh)
    has_bias = bias_ih is not None or bias_hh is not None
    three_h = int(weight_ih.shape[0])
    zeros = torch.zeros(three_h, dtype=weight_ih.dtype, device=weight_ih.device)
    if bias_ih is None:
        bias_ih = zeros
    if bias_hh is None:
        bias_hh = zeros
    cell = torch.nn.GRUCell(
        int(weight_ih.shape[1]),
        int(weight_hh.shape[1]),
        bias=has_bias,
        device=weight_ih.device,
        dtype=weight_ih.dtype,
    )
    with torch.no_grad():
        cell.weight_ih.copy_(weight_ih)
        cell.weight_hh.copy_(weight_hh)
        if has_bias:
            cell.bias_ih.copy_(bias_ih)
            cell.bias_hh.copy_(bias_hh)
        return cell(input, hx)


# gru_cell_gpu 的 cell 缓存。键 = 调用方传入的四个权重/bias 的 id()（缺位的 bias 记 None，
# 其 id() 恒定），值 = (这四个对象的引用..., cell)。
# 用 id() 而不是张量对象作键：dict/weakref 以 Tensor 作键会在比较时调用 Tensor.__eq__，
# 报 "Boolean value of Tensor with more than one value"；
# 值里持有张量强引用，保证张量存活、id 不被复用。
# 命中只按对象身份判断：调用方须保证同一组张量对象在两次调用之间不被原地改写（TTK 在
# 一次请求内用同一组对象反复调用，满足该前提）。
_GPU_GRUCELL_CACHE = {}


def gru_cell_gpu(input, hx, weight_ih, weight_hh, bias_ih=None, bias_hh=None):
    """GPU 三方腿专用：在 GPU 上走 torch.nn.GRUCell 官方接口，只返回 hy。

    TTK 按 third_party 声明在远端 GPU 服务器上解析，并以 callable(*张量) 契约直接调用本函数
    （输入张量已在 cuda 设备上）。该契约下没有入口给 nn.GRUCell 实例注入用例权重，故由
    本函数构造 nn.GRUCell、注入权重后 forward。同一组 (weight_ih, weight_hh, bias_ih,
    bias_hh) 入参复用已构造的 cell（bias 缺位以 None 参与，补零不参与），采集窗内只有
    forward 的 kernel。
    """
    _check_e2e_shapes(input, hx, weight_ih, weight_hh, bias_ih, bias_hh)
    has_bias = bias_ih is not None or bias_hh is not None
    params = (weight_ih, weight_hh, bias_ih, bias_hh)
    key = tuple(id(t) for t in params)
    cached = _GPU_GRUCELL_CACHE.get(key)
    if cached is not None and all(a is b for a, b in zip(cached[:4], params)):
        with torch.no_grad():
            return cached[4](input, hx)
    three_h = int(weight_ih.shape[0])
    zeros = torch.zeros(three_h, dtype=weight_ih.dtype, device=weight_ih.device)
    if bias_ih is None:
        bias_ih = zeros
    if bias_hh is None:
        bias_hh = zeros
    cell = torch.nn.GRUCell(
        int(weight_ih.shape[1]),
        int(weight_hh.shape[1]),
        bias=has_bias,
        device=weight_ih.device,
        dtype=weight_ih.dtype,
    )
    with torch.no_grad():
        cell.weight_ih.copy_(weight_ih)
        cell.weight_hh.copy_(weight_hh)
        if has_bias:
            cell.bias_ih.copy_(bias_ih)
            cell.bias_hh.copy_(bias_hh)
        _GPU_GRUCELL_CACHE[key] = (*params, cell)
        return cell(input, hx)


class ThnnGruCellE2ETestSpec:
    """E2E 通路参考真值：CPU 侧构造 torch.nn.GRUCell 并 forward。

    与设备侧执行（本模块 gru_cell）使用同一 PyTorch 上层接口；
    NPU 走 aten::_thnn_fused_gru_cell 的 PrivateUse1 kernel（被测算子），
    GPU 走同一 aten 的 CUDA 融合 kernel，CPU 走 aten 复合实现（linear +
    sigmoid/tanh）。实测等价性（2026-11-13，GPU 主机同权重对拍）：
    fp32 CPU vs CUDA 最大绝对差 2.38e-07（ULP 级）；inf/nan/极大值/负零四类
    边界的 NaN/Inf 位置完全一致；B=0/H=0 空张量正常；fp32/fp16/bf16 均可。
    cross_check 判据下 TTK 自动 Promote 到高精度域计算，半精度 matmul 累加
    差异（fp16 ~2e-3 / bf16 ~1.8e-2，2–4 ULP）不进入比对。
    """

    # GPU 三方腿：在 GPU 上走 torch.nn.GRUCell 官方接口。TTK 三方腿的调用契约是无状态函数
    # （callable(*张量)，nn.GRUCell 类在该契约下无法注入用例权重），故由本模块的 gru_cell_gpu
    # 承载：构造 nn.GRUCell → 注入权重 → forward，同一组权重张量对象复用已构造的 cell。
    # 以函数对象（spec 模式）声明，TTK 才会把本插件所在目录整树同步到远端 GPU 服务器。
    third_party = {"torch": gru_cell_gpu}

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L0"},
        "float16": {"standard": "cross_check", "level": "L0"},
        "bfloat16": {"standard": "cross_check", "level": "L0"},
    }

    def golden(input, hx, weight_ih, weight_hh, bias_ih=None, bias_hh=None, **kwargs):
        """CPU 参考：nn.GRUCell(input, hx)，权重/偏置由用例输入注入。"""
        _check_e2e_shapes(input, hx, weight_ih, weight_hh, bias_ih, bias_hh)
        has_bias = bias_ih is not None or bias_hh is not None
        dt = weight_ih.dtype

        def to_cpu(t):
            return t.detach().cpu() if isinstance(t, torch.Tensor) else None

        three_h = int(weight_ih.shape[0])
        zeros = torch.zeros(three_h, dtype=dt)
        if bias_ih is None:
            bias_ih = zeros
        if bias_hh is None:
            bias_hh = zeros
        cell = torch.nn.GRUCell(
            int(weight_ih.shape[1]),
            int(weight_hh.shape[1]),
            bias=has_bias,
            dtype=dt,
            device="cpu",
        )
        with torch.no_grad():
            cell.weight_ih.copy_(to_cpu(weight_ih))
            cell.weight_hh.copy_(to_cpu(weight_hh))
            if has_bias:
                cell.bias_ih.copy_(to_cpu(bias_ih))
                cell.bias_hh.copy_(to_cpu(bias_hh))
            return cell(to_cpu(input), to_cpu(hx))
