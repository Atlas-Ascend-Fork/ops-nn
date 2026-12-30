# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""AdvanceStep 独立 Golden：ACLNN（V1 & V2）+ GEIR（V1 & V2）+ torch（V1 & V2）。

GE op: AdvanceStep
  inputs : input_tokens, sampled_token_ids, input_positions, seq_lens,
           slot_mapping, block_tables [, spec_token, accepted_num (V2)]
  outputs: input_tokens, input_positions, seq_lens, slot_mapping (in-place)
  attrs  : num_seqs, num_queries, block_size（GEIR/torch CSV snake_case；
           ACLNN 侧 camelCase，两者均兼容）

golden 与 third_party（小算子拼接）共用同一向量化实现（保持输入设备）：
- ACLNN golden 按 C 头位置布局调用（V2 可选张量在属性之前）；
- GEIR golden 收 numpy，转 torch 计算后转回 numpy；
- torch golden（torch_npu.npu_advance_step_flashattn）与 ACLNN V1 位置布局
  一致，V1/V2 由 spec_token/accepted_num 是否传入决定。
third_party 全部解析（名字别名归一、属性 int 化、V1/V2 分派）在 __init__
一次完成并预绑定，__call__ 仅执行纯计算，不依赖位置。
"""

__spec__ = {
    "advance_step": "AdvanceStepGeirTestSpec",
    "aclnnAdvanceStep": "AclnnAdvanceStepTestSpec",
    "aclnnAdvanceStepV2": "AclnnAdvanceStepV2TestSpec",
    "torch_npu.npu_advance_step_flashattn": "TorchNpuAdvanceStepFlashattnTestSpec",
}

import numpy
import torch
from functools import partial

# int64 精确整数语义，判据 binary_equal；level 声明小算子拼接（third_party
# 类形式）三方比对级别 L0（最宽级）。
_L0 = {
    "int64": {"standard": "binary_equal", "level": "L0"},
}

_IN_NAMES = (
    "input_tokens",
    "sampled_token_ids",
    "input_positions",
    "seq_lens",
    "slot_mapping",
    "block_tables",
    "spec_token",
    "accepted_num",
)

# 三方入参名字别名：GEIR/torch 通路 snake_case，ACLNN 通路 camelCase（C 头
# 形参名；builtin 为 inputTokens，vendor 自定义包 inplace 张量带 Ref 后缀，
# V2 可选张量为 specTokenOptional/acceptedNumOptional）。全部兼容。
_TP_ALIASES = {
    "input_tokens": ("input_tokens", "inputTokens", "inputTokensRef"),
    "sampled_token_ids": ("sampled_token_ids", "sampledTokenIds"),
    "input_positions": ("input_positions", "inputPositions", "inputPositionsRef"),
    "seq_lens": ("seq_lens", "seqLens", "seqLensRef"),
    "slot_mapping": ("slot_mapping", "slotMapping", "slotMappingRef"),
    "block_tables": ("block_tables", "blockTables"),
    "spec_token": ("spec_token", "specTokenOptional"),
    "accepted_num": ("accepted_num", "acceptedNumOptional"),
}


def _attr(kw, *names, default=None):
    for n in names:
        if kw.get(n) is not None:
            return kw[n]
    return default


def _absent(t):
    """与 tiling CheckOptionalShapeExisting 对齐：None 或空张量（numel==0）
    的可选输入均视为未传入（走 V1 路径）。torch 张量用 numel()，numpy 用 size。"""
    if t is None:
        return True
    numel = getattr(t, "numel", None)
    return int(numel() if callable(numel) else t.size) == 0


def _advance_step_v1(
    input_tokens,
    sampled_token_ids,
    input_positions,
    seq_lens,
    slot_mapping,
    block_tables,
    num_seqs,
    num_queries,
    block_size,
):
    """V1 实现（向量化，保持输入设备），golden 与 third_party 共用。"""
    input_tokens = input_tokens.clone()
    input_positions = input_positions.clone()
    seq_lens = seq_lens.clone()
    slot_mapping = slot_mapping.clone()

    bt_flat = block_tables.reshape(-1)
    # REQUIREMENTS §4.2 公式：stride = shapeSize / dim0（与 tiling 实现一致）。
    # 此前写成 shape[1] if ndim==2 else 1，rank>=3 的 block_tables 下与 kernel 分歧
    bt_stride = block_tables.numel() // block_tables.shape[0]

    orig_seq = seq_lens[:num_queries].clone()
    input_tokens[:num_queries] = sampled_token_ids[:num_queries, 0]
    input_positions[:num_queries] = orig_seq
    seq_lens[:num_queries] = orig_seq + 1

    # 除法取 C++ 截断语义（与 kernel int64/int32 除法一致；非负契约域内 trunc == floor）
    block_index = torch.div(orig_seq, block_size, rounding_mode="trunc")
    block_offset = orig_seq - block_index * block_size
    # 行内列校验（与 kernel 一致，issue #6573 修正公式 + qMask 掩码）：
    # q∈[0, stride) 按平坦下标 stride*i + q 正常查表；越列（含跨行平坦下标与
    # 负值）防御性 slot 写 0——块号与余数同时屏蔽
    idx = torch.arange(num_queries, device=input_tokens.device, dtype=block_index.dtype)
    in_row = (block_index >= 0) & (block_index < bt_stride)
    safe_q = torch.where(in_row, block_index, torch.zeros_like(block_index))
    flat = bt_stride * idx + safe_q
    bt_val = torch.where(in_row, bt_flat[flat], torch.zeros_like(bt_flat[flat]))
    slot = bt_val * block_size + block_offset
    slot_mapping[:num_queries] = torch.where(in_row, slot, torch.zeros_like(slot))

    # padding 全量清零（kernel 密集处理，issue #7889 修复，替代旧 aivNum 步长稀疏标记）
    n_pad = num_seqs - num_queries
    if n_pad > 0:
        input_tokens[num_queries:] = 0
        input_positions[num_queries:] = 0
        slot_mapping[num_queries:] = -1

    return [input_tokens, input_positions, seq_lens, slot_mapping]


def _advance_step_v2(
    input_tokens,
    sampled_token_ids,
    input_positions,
    seq_lens,
    slot_mapping,
    block_tables,
    spec_token,
    accepted_num,
    num_seqs,
    block_size,
):
    """V2 实现（向量化，保持输入设备），golden 与 third_party 共用。"""
    token_each_reqs = sampled_token_ids.shape[1]
    spec_num = spec_token.shape[1]

    it2 = input_tokens.reshape(num_seqs, token_each_reqs).clone()
    ip2 = input_positions.reshape(num_seqs, token_each_reqs).clone()
    sl2 = seq_lens.reshape(num_seqs, token_each_reqs).clone()
    sm2 = slot_mapping.reshape(num_seqs, token_each_reqs).clone()

    acc = accepted_num.reshape(-1, 1).to(ip2.dtype)
    ip2 = ip2 + acc + 1
    sl2 = ip2 + 1

    bi = torch.div(ip2, block_size, rounding_mode="trunc")
    bo = ip2 - bi * block_size
    # 行内列校验（与 kernel qMask 掩码一致）：q∈[0, stride) 正常查表，
    # 越列（含跨行平坦下标与负值）防御性写 0（块号与余数同时屏蔽）
    in_row = (bi >= 0) & (bi < block_tables.shape[1])
    safe_bi = torch.where(in_row, bi, torch.zeros_like(bi))
    bt_val = block_tables.gather(1, safe_bi)
    slot = bt_val * block_size + bo
    sm2 = torch.where(in_row, slot, torch.zeros_like(slot))

    sent = torch.full(
        (num_seqs, 1),
        -1,
        dtype=sampled_token_ids.dtype,
        device=sampled_token_ids.device,
    )
    m = torch.argmin(torch.cat([sampled_token_ids, sent], dim=1), dim=1)
    gather_idx = torch.where(m == 0, torch.zeros_like(m), m - 1)
    prev = sampled_token_ids.gather(1, gather_idx.unsqueeze(1)).squeeze(1)
    last_token = torch.where(m == 0, torch.full_like(prev, -1), prev)

    it2[:, 0] = last_token
    it2[:, 1 : spec_num + 1] = spec_token

    return [it2.reshape(-1), ip2.reshape(-1), sl2.reshape(-1), sm2.reshape(-1)]


def _advance_step(
    input_tokens,
    sampled_token_ids,
    input_positions,
    seq_lens,
    slot_mapping,
    block_tables,
    num_seqs,
    num_queries,
    block_size,
    spec_token=None,
    accepted_num=None,
    **kwargs,
):
    """golden 统一入口：ACLNN V1 与 torch 通路（位置布局一致），V1/V2 由
    spec_token/accepted_num 是否传入决定（空张量视为未传入，与 tiling 对齐）。"""
    del kwargs
    if _absent(spec_token) or _absent(accepted_num):
        return _advance_step_v1(
            input_tokens,
            sampled_token_ids,
            input_positions,
            seq_lens,
            slot_mapping,
            block_tables,
            int(num_seqs),
            int(num_queries),
            int(block_size),
        )
    return _advance_step_v2(
        input_tokens,
        sampled_token_ids,
        input_positions,
        seq_lens,
        slot_mapping,
        block_tables,
        spec_token,
        accepted_num,
        int(num_seqs),
        int(block_size),
    )


def _aclnn_advance_step_v2(
    input_tokens,
    sampled_token_ids,
    input_positions,
    seq_lens,
    slot_mapping,
    block_tables,
    spec_token,
    accepted_num,
    numSeqs,
    numQueries,
    blockSize,
    **kwargs,
):
    """ACLNN V2 golden 入口（C 头位置布局：可选张量在属性之前）；空可选
    张量按 tiling 语义回落 V1。"""
    del kwargs
    if _absent(spec_token) or _absent(accepted_num):
        return _advance_step_v1(
            input_tokens,
            sampled_token_ids,
            input_positions,
            seq_lens,
            slot_mapping,
            block_tables,
            int(numSeqs),
            int(numQueries),
            int(blockSize),
        )
    del numQueries
    return _advance_step_v2(
        input_tokens,
        sampled_token_ids,
        input_positions,
        seq_lens,
        slot_mapping,
        block_tables,
        spec_token,
        accepted_num,
        int(numSeqs),
        int(blockSize),
    )


def _numpy_golden(*args, **kwargs):
    """kernel/GEIR 流程 golden：numpy 入参 → torch(CPU) 计算 → numpy 返回。"""
    vals = []
    for i, name in enumerate(_IN_NAMES):
        val = args[i] if i < len(args) else kwargs.get(name)
        vals.append(
            None if _absent(val) else torch.from_numpy(numpy.ascontiguousarray(val))
        )
    return [
        o.numpy()
        for o in _advance_step(
            *vals[:6],
            int(_attr(kwargs, "num_seqs", "numSeqs")),
            int(_attr(kwargs, "num_queries", "numQueries", default=0) or 0),
            int(_attr(kwargs, "block_size", "blockSize")),
            spec_token=vals[6],
            accepted_num=vals[7],
        )
    ]


class _AdvanceStepThirdParty:
    """torch 三方（小算子拼接）：复用 golden 向量化实现，在输入所在设备计算。

    全部解析放在 __init__：按 _TP_ALIASES 名字别名从合并参数池（**attrs 恒
    携带全部输入+属性）取值，GEIR/torch（snake_case）与 ACLNN（camelCase，
    builtin 与 vendor Ref 后缀两种拼写）通路通用；属性 int 化并完成 V1/V2
    分派后预绑定实现。__call__ 不做任何解析，仅执行纯计算。
    """

    def __init__(self, **attrs):
        kw = dict(attrs)

        def _get(name):
            for alias in _TP_ALIASES[name]:
                v = kw.get(alias)
                if v is not None and not _absent(v):
                    return v
            return None

        vals = [_get(n) for n in _IN_NAMES]
        num_seqs = int(_attr(kw, "num_seqs", "numSeqs"))
        num_queries = int(_attr(kw, "num_queries", "numQueries", default=0) or 0)
        block_size = int(_attr(kw, "block_size", "blockSize"))

        # 与 tiling / golden 对齐：任一可选输入缺失或为空即回落 V1。
        # _get 已将空张量归一化为 None；仅两者均非空时走 V2。
        if vals[6] is None or vals[7] is None:
            self._run = partial(
                _advance_step_v1, *vals[:6], num_seqs, num_queries, block_size
            )
        else:
            self._run = partial(_advance_step_v2, *vals[:8], num_seqs, block_size)

    def __call__(self):
        return list(self._run())


class AdvanceStepGeirTestSpec:
    """AdvanceStep TestSpec (kernel/GEIR pathway, numpy 契约)。"""

    golden = staticmethod(_numpy_golden)
    third_party = {"torch": _AdvanceStepThirdParty}
    tolerance = _L0


class AclnnAdvanceStepTestSpec:
    """AdvanceStep TestSpec (ACLNN V1 pathway, aclnnAdvanceStep)."""

    golden = staticmethod(_advance_step)
    third_party = {"torch": _AdvanceStepThirdParty}
    tolerance = _L0


class AclnnAdvanceStepV2TestSpec:
    """AdvanceStep TestSpec (ACLNN V2 pathway, aclnnAdvanceStepV2)."""

    golden = staticmethod(_aclnn_advance_step_v2)
    third_party = {"torch": _AdvanceStepThirdParty}
    tolerance = _L0


class TorchNpuAdvanceStepFlashattnTestSpec:
    """AdvanceStep TestSpec (torch pathway, torch_npu.npu_advance_step_flashattn)."""

    golden = staticmethod(_advance_step)
    third_party = {"torch": _AdvanceStepThirdParty}
    tolerance = _L0


if __name__ == "__main__":
    # V1 语义锚点：ns=2, nq=1, bs=4, bt=[[7,8]], sl=[3,5]
    #   → ip[0]=旧sl=3, sl[0]=4, slot=(7+2*0)*4+3=31；padding 行1: 0/0/-1
    v1_in = (
        torch.tensor([111, 222]),
        torch.tensor([[42]]),
        torch.tensor([0, 0]),
        torch.tensor([3, 5]),
        torch.tensor([0, 0]),
        torch.tensor([[7, 8]]),
    )
    out = _advance_step_v1(*v1_in, 2, 1, 4)
    assert torch.equal(out[0], torch.tensor([42, 0]))
    assert torch.equal(out[1], torch.tensor([3, 0]))
    assert torch.equal(out[2], torch.tensor([4, 5]))
    assert torch.equal(out[3], torch.tensor([31, -1]))

    # V2 语义锚点：ns=1, bs=4, ip=[1,1], sids=[[9,-1]], spec=[[7]], acc=[1]
    #   → ip2=1+1+1=3, sl2=4, slot=5*4+3=23；首个 -1 哨兵在 idx1 → lastToken=9
    v2_in = (
        torch.tensor([0, 0]),
        torch.tensor([[9, -1]]),
        torch.tensor([1, 1]),
        torch.tensor([1, 1]),
        torch.tensor([0, 0]),
        torch.tensor([[5, 6]]),
        torch.tensor([[7]]),
        torch.tensor([1]),
    )
    out2 = _advance_step_v2(*v2_in, 1, 4)
    assert torch.equal(out2[0], torch.tensor([9, 7]))
    assert torch.equal(out2[1], torch.tensor([3, 3]))
    assert torch.equal(out2[2], torch.tensor([4, 4]))
    assert torch.equal(out2[3], torch.tensor([23, 23]))

    # third_party 多通路绑定自检：__init__ 按名捕获全池，__call__ 纯计算，
    # 与 golden 统一入口逐项 binary_equal
    for label, pool in (
        (
            "geir/torch-snake",
            dict(
                zip(
                    (
                        "input_tokens",
                        "sampled_token_ids",
                        "input_positions",
                        "seq_lens",
                        "slot_mapping",
                        "block_tables",
                    ),
                    v1_in,
                ),
                num_seqs=2,
                num_queries=1,
                block_size=4,
            ),
        ),
        (
            "aclnn-builtin-camel",
            dict(
                zip(
                    (
                        "inputTokens",
                        "sampledTokenIds",
                        "inputPositions",
                        "seqLens",
                        "slotMapping",
                        "blockTables",
                    ),
                    v1_in,
                ),
                numSeqs=2,
                numQueries=1,
                blockSize=4,
            ),
        ),
        (
            "aclnn-vendor-ref",
            dict(
                zip(
                    (
                        "inputTokensRef",
                        "sampledTokenIds",
                        "inputPositionsRef",
                        "seqLensRef",
                        "slotMappingRef",
                        "blockTables",
                    ),
                    v1_in,
                ),
                numSeqs=2,
                numQueries=1,
                blockSize=4,
            ),
        ),
    ):
        outs = _AdvanceStepThirdParty(**pool)()
        for a, b in zip(out, outs):
            assert torch.equal(a, b), f"V1 third_party mismatch [{label}]"

    for label, pool in (
        (
            "geir/torch-snake",
            dict(
                zip(
                    (
                        "input_tokens",
                        "sampled_token_ids",
                        "input_positions",
                        "seq_lens",
                        "slot_mapping",
                        "block_tables",
                        "spec_token",
                        "accepted_num",
                    ),
                    v2_in,
                ),
                num_seqs=1,
                num_queries=1,
                block_size=4,
            ),
        ),
        (
            "aclnn-vendor-ref",
            dict(
                zip(
                    (
                        "inputTokensRef",
                        "sampledTokenIds",
                        "inputPositionsRef",
                        "seqLensRef",
                        "slotMappingRef",
                        "blockTables",
                        "specTokenOptional",
                        "acceptedNumOptional",
                    ),
                    v2_in,
                ),
                numSeqs=1,
                numQueries=1,
                blockSize=4,
            ),
        ),
    ):
        outs = _AdvanceStepThirdParty(**pool)()
        for a, b in zip(out2, outs):
            assert torch.equal(a, b), f"V2 third_party mismatch [{label}]"

    # 任一可选张量缺失或为空时，所有参考入口均须与 tiling 一样回落 V1。
    empty_spec = torch.zeros(2, 0, dtype=torch.int64)
    empty_acc = torch.zeros(0, dtype=torch.int64)
    full_spec = torch.ones(2, 1, dtype=torch.int64)
    full_acc = torch.ones(2, dtype=torch.int64)
    for label, spec, acc in (
        ("both-none", None, None),
        ("both-empty", empty_spec, empty_acc),
        ("none-empty", None, empty_acc),
        ("empty-none", empty_spec, None),
        ("spec-only", full_spec, None),
        ("acc-only", None, full_acc),
        ("spec-empty-acc", full_spec, empty_acc),
        ("empty-spec-acc", empty_spec, full_acc),
    ):
        outs = _aclnn_advance_step_v2(*v1_in, spec, acc, 2, 1, 4)
        np_out = _numpy_golden(
            *[t.numpy() for t in v1_in],
            None if spec is None else spec.numpy(),
            None if acc is None else acc.numpy(),
            num_seqs=2,
            num_queries=1,
            block_size=4,
        )
        tp = _AdvanceStepThirdParty(
            **dict(zip(_IN_NAMES[:6], v1_in)),
            spec_token=spec,
            accepted_num=acc,
            num_seqs=2,
            num_queries=1,
            block_size=4,
        )
        for a, b, c, d in zip(out, outs, np_out, tp()):
            assert torch.equal(a, b), f"aclnn-v2 optional fallback mismatch [{label}]"
            assert (a.numpy() == c).all(), f"numpy optional fallback mismatch [{label}]"
            assert torch.equal(a, d), (
                f"third_party optional fallback mismatch [{label}]"
            )

    print(
        "golden self-smoke OK: V1/V2 语义锚点 + third_party 多通路绑定 + "
        "8 类可选输入 V1 回落 binary_equal"
    )
