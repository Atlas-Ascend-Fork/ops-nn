# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

_SPEC = importlib.util.spec_from_file_location(
    "sigmoid_focal_loss_grad_golden_under_test", Path(__file__).with_name("golden.py")
)
golden = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(golden)
_TorchSigmoidFocalLossGrad = golden._TorchSigmoidFocalLossGrad
sigmoid_focal_loss_grad_golden = golden.sigmoid_focal_loss_grad_golden


class SigmoidFocalLossGradGoldenTest(unittest.TestCase):
    def test_native_fp16_reference_accumulates_extreme_logits_in_fp32(self):
        pred = torch.tensor([[-20.0, 0.0, 20.0]], dtype=torch.float16)
        target = torch.tensor([[0, 0, 1]], dtype=torch.int32)
        dout = torch.ones_like(pred, dtype=torch.float32)
        result = _TorchSigmoidFocalLossGrad()(pred, target, dout)[0]
        self.assertEqual(result.dtype, torch.float16)
        self.assertTrue(torch.isfinite(result).all().item())
        self.assertAlmostEqual(result[0, 0].item(), -0.25 / 3, delta=1e-4)
        self.assertAlmostEqual(result[0, 2].item(), 0.75 / 3, delta=1e-4)

    def test_promote_preserves_fp64_products_below_fp32_range(self):
        pred = torch.zeros((1, 1), dtype=torch.float64)
        target = torch.zeros((1, 1), dtype=torch.int32)
        scale = torch.full_like(pred, 1e-25)
        result = sigmoid_focal_loss_grad_golden(
            pred, target, scale, scale, gamma=0.0, golden_mode="Promote"
        )[0]
        self.assertEqual(result.dtype, torch.float64)
        self.assertAlmostEqual(result.item(), -1.25e-51, delta=1e-65)

    def test_mixed_promoted_inputs_use_the_higher_compute_precision(self):
        pred = torch.zeros((1, 1), dtype=torch.float32)
        target = torch.zeros((1, 1), dtype=torch.int32)
        scale = torch.full((1, 1), 1e-25, dtype=torch.float64)
        result = sigmoid_focal_loss_grad_golden(
            pred, target, scale, scale, gamma=0.0, golden_mode="Promote"
        )[0]
        self.assertEqual(result.dtype, torch.float64)
        self.assertLess(result.item(), 0.0)

    def test_float32_output_dtype_does_not_depend_on_input_values(self):
        pred = torch.zeros((1, 1), dtype=torch.float32)
        target = torch.zeros((1, 1), dtype=torch.int32)
        result = sigmoid_focal_loss_grad_golden(pred, target, torch.ones_like(pred))[0]
        self.assertEqual(result.dtype, torch.float32)

    def test_promote_keeps_unrounded_reference_values(self):
        pred = torch.zeros((1, 3), dtype=torch.float32)
        target = torch.zeros((1, 3), dtype=torch.int32)
        result = sigmoid_focal_loss_grad_golden(
            pred, target, torch.ones_like(pred), gamma=0.0, golden_mode="Promote"
        )[0]
        self.assertFalse(torch.equal(result, result.half().float()))

    def test_float_attributes_match_the_ir_float32_values(self):
        pred = torch.zeros((1, 1), dtype=torch.float64)
        target = torch.ones((1, 1), dtype=torch.int32)
        alpha = 0.9045609908512361
        rounded_alpha = torch.tensor(alpha, dtype=torch.float32).item()
        outputs = [
            sigmoid_focal_loss_grad_golden(
                pred,
                target,
                torch.ones_like(pred),
                alpha=value,
                gamma=0.0,
                golden_mode="Promote",
            )[0]
            for value in (alpha, rounded_alpha)
        ]
        self.assertTrue(torch.equal(*outputs))

    def test_chunks_use_the_full_tensor_mean_and_preserve_the_tail(self):
        pred = torch.zeros((3, 7), dtype=torch.float64)
        target = torch.zeros((3, 7), dtype=torch.int32)
        dout = torch.arange(1, 22, dtype=torch.float64).reshape(3, 7)
        with patch.object(golden, "_CHUNK_ELEMENTS", 4):
            result = sigmoid_focal_loss_grad_golden(
                pred, target, dout, gamma=0.0, golden_mode="Promote"
            )[0]
        torch.testing.assert_close(result, (-0.125 * dout) / 21, rtol=1e-15, atol=0)

    def test_chunks_preserve_scalar_dout_broadcast(self):
        pred = torch.zeros((3, 7), dtype=torch.float32)
        target = torch.zeros((3, 7), dtype=torch.int32)
        with patch.object(golden, "_CHUNK_ELEMENTS", 4):
            result = sigmoid_focal_loss_grad_golden(
                pred, target, torch.tensor(2.0), gamma=0.0, reduction="none"
            )[0]
        self.assertTrue(torch.equal(result, torch.full_like(pred, -0.25)))

    def test_promote_uses_the_exact_fp32_clamp_boundary(self):
        pred = torch.tensor([[-1000.0]], dtype=torch.float64)
        target = torch.ones((1, 1), dtype=torch.int32)
        result = sigmoid_focal_loss_grad_golden(
            pred,
            target,
            torch.ones_like(pred),
            gamma=-0.5,
            reduction="none",
            golden_mode="Promote",
        )[0]
        # p=0, q=1: dneg=(1-alpha)*sqrt(FP32_MIN_NORMAL) = 0.75*2^-63.
        expected = torch.full_like(pred, 0.75 * math.ldexp(1.0, -63))
        torch.testing.assert_close(result, expected, rtol=2e-13, atol=0)

    def test_promote_matches_autograd_of_the_forward_loss(self):
        pred = torch.tensor(
            [[-3.0, -1.0, 0.25], [0.5, 1.5, 3.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        target = torch.tensor([[0, 1, 1], [1, 0, 0]], dtype=torch.int32)
        dout = torch.linspace(-2.0, 3.0, 6, dtype=torch.float64).reshape_as(pred)
        weight = torch.linspace(0.2, 1.4, 6, dtype=torch.float64).reshape_as(pred)
        alpha = 0.25
        for gamma in (0.0, 0.5, 2.0, -0.5):
            with self.subTest(gamma=gamma):
                p = torch.sigmoid(pred)
                positive = (
                    alpha * (1 - p) ** gamma * torch.nn.functional.softplus(-pred)
                )
                negative = (1 - alpha) * p**gamma * torch.nn.functional.softplus(pred)
                loss = torch.where(target == 0, positive, negative) * weight * dout
                expected = torch.autograd.grad(loss.mean(), pred)[0]
                with patch.object(golden, "_CHUNK_ELEMENTS", 4):
                    result = sigmoid_focal_loss_grad_golden(
                        pred.detach(),
                        target,
                        dout,
                        weight,
                        alpha=alpha,
                        gamma=gamma,
                        golden_mode="Promote",
                    )[0]
                torch.testing.assert_close(result, expected, rtol=2e-13, atol=2e-15)


if __name__ == "__main__":
    unittest.main()
