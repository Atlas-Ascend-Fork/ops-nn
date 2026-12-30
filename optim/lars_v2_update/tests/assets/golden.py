# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TTK kernel TestSpec for lars_v2_update.

LARS-V2 update formula using torch primitives, aligned with the CANN
lars_v2_update operator (arch35, Ascend950).

Formula:
    w_norm = sqrt(w_square_sum)
    g_norm = sqrt(g_square_sum)
    coeff = (hyperpara * w_norm) / (weight_decay * w_norm + g_norm + epsilon)
    if use_clip:
        coeff = clamp(coeff / learning_rate, 0, 1)
    grad_weight = addcmul(g, w, weight_decay)   # FMA, matches NPU MulAddDst
    g_new = grad_weight * coeff

精度域策略：输入精度归一化由 TTK 承担（golden_mode=Promote / cross_check 协议），
golden 不做手动 dtype 变换，在收到的精度域内原生计算。算子契约仅 DT_FLOAT，
计算链天然 FP32。

三方比对：CPU torch（golden）+ GPU torch（third party）+ NPU 本算子——
同一公式、同一精度域，无手动升精度差异。

特殊值语义（裁定 A）：hyperpara/epsilon 传 inf/nan 不拦截，按 IEEE 754 透传
（hyperpara=inf → g_new 全 ±Inf；nan → 全 NaN；epsilon=inf → coeff=0 → 全零），
与输入 NaN 传播策略一致。
"""

import numpy

__spec__ = {"lars_v2_update": "LarsV2UpdateTestSpec"}


def lars_v2_update_golden(
    w,
    g,
    w_square_sum,
    g_square_sum,
    weight_decay,
    learning_rate,
    hyperpara=0.001,
    epsilon=1e-5,
    use_clip=False,
    **kwargs,
):
    """CPU 侧 torch golden：torch 原语拼接，在收到的精度域内原生计算。

    低精度输入（若契约外到达）由 TTK（golden_mode=Promote）升 FP32，
    golden 不做任何手动 dtype 变换；输出精度对齐由 TTK 比对侧承担。
    """
    import torch

    def _to_torch(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu()
        return torch.from_numpy(numpy.asarray(x))

    w = _to_torch(w)
    g = _to_torch(g)
    w_square_sum = _to_torch(w_square_sum)
    g_square_sum = _to_torch(g_square_sum)
    weight_decay = _to_torch(weight_decay)
    learning_rate = _to_torch(learning_rate)
    hyperpara = float(hyperpara)
    epsilon = float(epsilon)
    use_clip = bool(use_clip)

    # abs before sqrt per spec.yaml math_semantics (np.sqrt(np.abs(·))):
    # defends against negative zero / tiny negative FP accumulation sums.
    weight_norm = torch.sqrt(torch.abs(w_square_sum))
    grad_norm = torch.sqrt(torch.abs(g_square_sum))

    coeff = torch.div(
        torch.mul(weight_norm, hyperpara),
        torch.add(torch.add(torch.mul(weight_norm, weight_decay), grad_norm), epsilon),
    )

    if use_clip:
        coeff = torch.clamp(torch.div(coeff, learning_rate), min=0.0, max=1.0)

    grad_weight = torch.addcmul(g, w, weight_decay)
    g_new = torch.mul(grad_weight, coeff)
    return [g_new.cpu().numpy()]


class _TorchLarsV2Update:
    """GPU 侧 torch 三方：同一公式、同一精度域，无手动 dtype 变换。"""

    def __init__(self, *, hyperpara=0.001, epsilon=1e-5, use_clip=False, **kwargs):
        self.hyperpara = float(hyperpara)
        self.epsilon = float(epsilon)
        self.use_clip = bool(use_clip)

    def __call__(
        self, w, g, w_square_sum, g_square_sum, weight_decay, learning_rate, **kwargs
    ):
        import torch

        # abs before sqrt per spec.yaml math_semantics (same guard as the CPU golden).
        weight_norm = torch.sqrt(torch.abs(torch.as_tensor(w_square_sum)))
        grad_norm = torch.sqrt(torch.abs(torch.as_tensor(g_square_sum)))

        coeff = torch.div(
            torch.mul(weight_norm, self.hyperpara),
            torch.add(
                torch.add(torch.mul(weight_norm, weight_decay), grad_norm), self.epsilon
            ),
        )

        if self.use_clip:
            coeff = torch.clamp(torch.div(coeff, learning_rate), min=0.0, max=1.0)

        grad_weight = torch.addcmul(g, w, weight_decay)
        g_new = torch.mul(grad_weight, coeff)
        return [g_new]


class LarsV2UpdateTestSpec:
    """LarsV2Update 算子测试规范（kernel 流程，numpy 入参）。"""

    golden = staticmethod(lars_v2_update_golden)
    third_party = {"torch": _TorchLarsV2Update}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L0"},
    }


if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(42)
    n = 512
    w = rng.uniform(0.01, 1.0, n).astype(np.float32)
    g = rng.uniform(0.01, 1.0, n).astype(np.float32)
    wss = np.array([float(np.sum(w.astype(np.float64) ** 2))], dtype=np.float32)
    gss = np.array([float(np.sum(g.astype(np.float64) ** 2))], dtype=np.float32)
    wd = np.array([0.01], dtype=np.float32)
    lr = np.array([0.1], dtype=np.float32)

    out = lars_v2_update_golden(
        w, g, wss, gss, wd, lr, hyperpara=0.001, epsilon=1e-5, use_clip=True
    )[0]
    # 独立 numpy 参考
    wn = np.sqrt(np.abs(wss[0]))
    gn = np.sqrt(np.abs(gss[0]))
    coeff = (0.001 * wn) / (0.01 * wn + gn + 1e-5)
    coeff = np.clip(coeff / lr[0], 0.0, 1.0)
    ref = (g + w * wd[0]) * coeff
    assert out.dtype == np.float32 and out.shape == w.shape
    assert np.allclose(out, ref.astype(np.float32), rtol=1e-6, atol=1e-7), (
        "formula mismatch"
    )

    # 特殊值透传（裁定 A 四种行为）
    o = lars_v2_update_golden(w, g, wss, gss, wd, lr, hyperpara=float("inf"))[0]
    assert np.all(np.isinf(o)), "hyperpara=inf -> all Inf"
    o = lars_v2_update_golden(w, g, wss, gss, wd, lr, hyperpara=float("nan"))[0]
    assert np.all(np.isnan(o)), "hyperpara=nan -> all NaN"
    o = lars_v2_update_golden(w, g, wss, gss, wd, lr, epsilon=float("inf"))[0]
    assert np.all(o == 0), "epsilon=inf -> coeff=0 -> all zero"
    o = lars_v2_update_golden(w, g, np.array([np.nan], np.float32), gss, wd, lr)[0]
    assert np.all(np.isnan(o)), "input NaN propagates"

    # 空 Tensor
    o = lars_v2_update_golden(
        np.zeros(0, np.float32), np.zeros(0, np.float32), wss, gss, wd, lr
    )[0]
    assert o.shape == (0,), "empty in -> empty out"

    print("golden self-smoke OK")
