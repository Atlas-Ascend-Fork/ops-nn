#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import json
import sys
import torch
import numpy as np
from bfloat16 import bfloat16


def _cast(values, dtype):
    if dtype == "bfloat16":
        return values.astype(bfloat16)
    return values.astype(dtype)


def gen_golden_data(
    x_shape, x_dtype, x_format, beta_shape, epsilon, mean_dtype, training="False"
):
    x_shape = eval(x_shape)
    beta_shape = eval(beta_shape)
    training = str(training).lower() == "true"

    # Use channel-dependent inputs (rather than constants) so a wrong channel
    # dimension or a mis-indexed parameter produces a visible mismatch.
    rng = np.random.default_rng(2026)
    channels = beta_shape[0]
    x = _cast(rng.uniform(-2.0, 2.0, size=x_shape), x_dtype)
    channel_values = np.linspace(-1.5, 1.5, num=channels)
    mean = _cast(channel_values, mean_dtype)
    var = _cast(np.linspace(0.5, 1.5, num=channels), mean_dtype)
    beta = _cast(channel_values[::-1], x_dtype)
    gamma = _cast(np.linspace(0.5, 1.5, num=channels), x_dtype)

    x.tofile("./x.bin")
    mean.tofile("./mean.bin")
    var.tofile("./var.bin")
    beta.tofile("./beta.bin")
    gamma.tofile("./gamma.bin")

    promote_dtype = "float32" if x_dtype in ("bfloat16", "float16") else "float64"
    x = x.astype(promote_dtype)
    mean = mean.astype(promote_dtype)
    var = var.astype(promote_dtype)
    beta = beta.astype(promote_dtype)
    gamma = gamma.astype(promote_dtype)

    tensor_x = torch.from_numpy(x)
    tensor_mean = torch.from_numpy(mean)
    tensor_var = torch.from_numpy(var)
    tensor_beta = torch.from_numpy(beta)
    tensor_gamma = torch.from_numpy(gamma)

    if x_format == "NHWC":
        tensor_x = tensor_x.permute(0, 3, 1, 2)
    if x_format == "NDHWC":
        tensor_x = tensor_x.permute(0, 4, 1, 2, 3)

    res = torch.ops.aten.native_batch_norm(
        input=tensor_x,
        weight=tensor_gamma,
        bias=tensor_beta,
        running_mean=tensor_mean,
        running_var=tensor_var,
        training=training,
        momentum=0.1,
        eps=float(epsilon),
    )

    y = res[0]
    if x_format == "NHWC":
        y = y.permute(0, 2, 3, 1)
    if x_format == "NDHWC":
        y = y.permute(0, 2, 3, 4, 1)
    y = _cast(y.numpy(), x_dtype)

    y.tofile("./golden_y.bin")

    running_mean = _cast(tensor_mean.numpy(), mean_dtype)
    running_var = _cast(tensor_var.numpy(), mean_dtype)
    save_mean = (
        res[1].numpy().astype(np.float32)
        if res[1] is not None and res[1].numel() > 0
        else np.empty(0, dtype=np.float32)
    )
    save_rstd = (
        res[2].numpy().astype(np.float32)
        if res[2] is not None and res[2].numel() > 0
        else np.empty(0, dtype=np.float32)
    )

    running_mean.tofile("./golden_running_mean.bin")
    running_var.tofile("./golden_running_var.bin")
    save_mean.tofile("./golden_save_mean.bin")
    save_rstd.tofile("./golden_save_rstd.bin")
    with open("./golden_meta.json", "w", encoding="utf-8") as f:
        json.dump({"mean_dtype": mean_dtype, "training": training}, f)


if __name__ == "__main__":
    gen_golden_data(*sys.argv[1:])
