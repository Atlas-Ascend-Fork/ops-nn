# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import unittest

import torch
import torch.nn.functional as F
import torch_npu

import cann_ops_nn as ops


class TestChunkLoss(unittest.TestCase):
    def test_meta(self):
        hidden = torch.empty(
            8, 64, device="meta", dtype=torch.float16, requires_grad=True
        )
        weight = torch.empty(
            128, 64, device="meta", dtype=hidden.dtype, requires_grad=True
        )
        labels = torch.empty(8, device="meta", dtype=torch.long)
        loss, maximum, total, dh = ops.chunk_loss(hidden, weight, labels)
        self.assertEqual(loss.shape, ())
        self.assertEqual(loss.dtype, torch.float32)
        for stat in (maximum, total):
            self.assertEqual(stat.shape, labels.shape)
            self.assertEqual(stat.dtype, torch.float32)
            self.assertFalse(stat.requires_grad)
        self.assertFalse(dh.requires_grad)
        loss.backward()
        self.assertEqual(hidden.grad.shape, hidden.shape)
        self.assertEqual(weight.grad.shape, weight.shape)

    def test_partial_gradients(self):
        labels = torch.empty(8, device="meta", dtype=torch.long)
        for train_hidden in (True, False):
            x = torch.empty(
                8, 64, device="meta", dtype=torch.float16, requires_grad=train_hidden
            )
            w = torch.empty(
                128, 64, device="meta", dtype=x.dtype, requires_grad=not train_hidden
            )
            loss, maximum, total, dh = ops.chunk_loss(x, w, labels)
            expected = (dh,) if train_hidden else (x, w, labels, maximum, total)
            saved = loss.grad_fn.saved_tensors
            self.assertEqual(len(saved), len(expected))
            for actual, original in zip(saved, expected):
                self.assertIs(actual, original)
            loss.backward()
            self.assertEqual(x.grad is not None, train_hidden)
            self.assertEqual(w.grad is not None, not train_hidden)

    @unittest.skipUnless(torch_npu.npu.is_available(), "requires NPU")
    def test_forward_backward(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(17)
                x = torch.randn(32, 128).to(dtype)
                w = (torch.randn(512, 128) * 0.05).to(dtype)
                y = torch.randint(512, (32,))
                y[::5] = -1
                hidden = x.npu().requires_grad_()
                weight = w.npu().requires_grad_()
                labels = y.npu()
                loss, maximum, total, dh = ops.chunk_loss(
                    hidden, weight, labels, 0.125, -1
                )
                (loss * 2.5).backward()

                with torch.no_grad():
                    dw = ops.chunk_loss_grad(
                        hidden,
                        weight,
                        labels,
                        maximum,
                        total,
                        torch.full_like(loss, 2.5),
                        0.125,
                        -1,
                    )
                torch.testing.assert_close(dw, weight.grad)
                logits = F.linear(x.float(), w.float()).requires_grad_()
                ref = (
                    F.cross_entropy(logits, y, reduction="sum", ignore_index=-1) * 0.125
                )
                (dz,) = torch.autograd.grad(ref, logits)
                torch.testing.assert_close(loss.cpu(), ref, rtol=0.003, atol=0.001)
                tol = dict(rtol=0.02, atol=0.002)
                torch.testing.assert_close(dh.cpu().float(), dz @ w.float(), **tol)
                torch.testing.assert_close(
                    hidden.grad.cpu().float(), (dz @ w.float()) * 2.5, **tol
                )
                torch.testing.assert_close(
                    weight.grad.cpu().float(), (dz.T @ x.float()) * 2.5, **tol
                )

    @unittest.skipUnless(torch_npu.npu.is_available(), "requires NPU")
    def test_weight_only_scalar_backward(self):
        # A frozen backbone needs only dW. backward() supplies a scalar one.
        torch.manual_seed(17)
        x = torch.randn(16, 128).half()
        w = (torch.randn(512, 128) * 0.05).half()
        y = torch.randint(512, (16,))
        hidden = x.npu()
        weight = w.npu().requires_grad_()
        loss = ops.chunk_loss(hidden, weight, y.npu())[0]
        self.assertEqual(loss.shape, ())
        loss.backward()
        self.assertIsNone(hidden.grad)

        ref_w = w.float().requires_grad_()
        ref = F.cross_entropy(F.linear(x.float(), ref_w), y, reduction="sum")
        ref.backward()
        torch.testing.assert_close(
            weight.grad.cpu().float(), ref_w.grad, rtol=0.02, atol=0.002
        )

    @unittest.skipUnless(torch_npu.npu.is_available(), "requires NPU")
    def test_shared_weight_across_chunks(self):
        # Include a short final chunk and use one normalization factor for all chunks.
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(17)
                x = torch.randn(35, 128).to(dtype)
                w = (torch.randn(512, 128) * 0.05).to(dtype)
                y = torch.randint(512, (35,))
                y[::5] = -100
                alpha = 1.0 / (y != -100).sum().item()
                hidden = x.npu().requires_grad_()
                weight = w.npu().requires_grad_()
                labels = y.npu()
                loss = sum(
                    ops.chunk_loss(h, weight, target, alpha)[0]
                    for h, target in zip(hidden.split(16), labels.split(16))
                )
                dx, dw = torch.autograd.grad(-1.75 * loss, (hidden, weight))

                ref_x = x.float().requires_grad_()
                ref_w = w.float().requires_grad_()
                ref = F.cross_entropy(F.linear(ref_x, ref_w), y)
                ref_dx, ref_dw = torch.autograd.grad(-1.75 * ref, (ref_x, ref_w))
                torch.testing.assert_close(loss.cpu(), ref, rtol=0.003, atol=0.001)
                tol = dict(rtol=0.02, atol=0.002)
                torch.testing.assert_close(dx.cpu().float(), ref_dx, **tol)
                torch.testing.assert_close(dw.cpu().float(), ref_dw, **tol)


if __name__ == "__main__":
    unittest.main()
