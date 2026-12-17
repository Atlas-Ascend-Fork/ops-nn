#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# Golden reference for aclnnMatMulAccFp32: acc[M, N] = a[M, K] @ b[K, N], fp16 in / fp32 accumulator out.
# The accumulator is computed in fp32 (upcast the fp16 inputs before the matmul) so the golden
# is the "ideal" fp32 accumulator, matching the operator contract.

import torch


def mat_mul_acc_fp32_golden(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.dim() == 2 and b.dim() == 2, "a/b must be 2-D"
    assert a.shape[1] == b.shape[0], "a cols must equal b rows"
    acc = torch.matmul(a.to(torch.float32), b.to(torch.float32))
    return acc
