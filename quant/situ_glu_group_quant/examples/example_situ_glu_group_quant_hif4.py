# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SituGluGroupQuant torch 扩展调用示例：hifloat4 量化（quant_mode = 1）。

包含单算子模式和 TorchAir 图模式两种调用。

hifloat4 量化仅支持 ascend960dt / ascend960pr，并且需要 CANN 9.3.0 及以上版本和本仓库的 cann_ops_nn
扩展包。在只支持 MX 量化的芯片（如 Ascend950）上调试时，把下面的 quant_mode、dst_type 改为 0、36。

运行方式（仓库根目录）：
python quant/situ_glu_group_quant/examples/example_situ_glu_group_quant_hif4.py
"""

import torch
import torch_npu  # noqa: F401  # Register the NPU device backend.
import torchair
import cann_ops_nn

torch.npu.set_device(0)

# x 的最后一维是 gate / up 两半的拼接（2 * EPR）；hifloat4 量化要求 x 末维为 128 的倍数
M, EPR = 4096, 3072
x = torch.randn(M, 2 * EPR, dtype=torch.bfloat16).npu()

# quant_mode = 1 为 hifloat4 量化，此时 dst_type 必须为 42；dst_type_max、round_mode 不生效
quant_mode, dst_type = 1, 42

# 全行模式：不传 group_index，处理全部 M 行
y, y_scale = cann_ops_nn.situ_glu_group_quant(
    x, quant_mode=quant_mode, dst_type=dst_type, group_list_type=1
)
torch.npu.synchronize()
print(y.shape, y_scale.shape, y.dtype, y_scale.dtype)
# torch.Size([4096, 1536]) torch.Size([4096, 48, 1]) torch.uint8 torch.float32

# 分组模式（128 个专家，每个专家 32 行）：只处理前 sum(group_index) 行
group_index = torch.full((128,), 32, dtype=torch.int64).npu()
y, y_scale = cann_ops_nn.situ_glu_group_quant(
    x,
    group_index=group_index,
    quant_mode=quant_mode,
    dst_type=dst_type,
    group_list_type=1,
)
torch.npu.synchronize()
print(y.shape, y_scale.shape, y.dtype, y_scale.dtype)
# torch.Size([4096, 1536]) torch.Size([4096, 48, 1]) torch.uint8 torch.float32

# beta、linear_beta、activate_left、weight 的用法与 MX 量化相同，例如：
w = torch.rand(M, dtype=torch.float32).npu() + 0.5
y, y_scale = cann_ops_nn.situ_glu_group_quant(
    x,
    weight=w,
    beta=1.0,
    linear_beta=2.0,
    activate_left=False,
    quant_mode=quant_mode,
    dst_type=dst_type,
    group_list_type=1,
)
torch.npu.synchronize()
print(y.shape, y_scale.shape, y.dtype, y_scale.dtype)

# 图模式（TorchAir）：导入 cann_ops_nn 时图模式转换器已自动注册，这里直接使用 torch.compile。
# 图模式依赖 torchair。


class SituGluGroupQuantModel(torch.nn.Module):
    def forward(self, x, group_index):
        return cann_ops_nn.situ_glu_group_quant(
            x,
            group_index=group_index,
            quant_mode=quant_mode,
            dst_type=dst_type,
            group_list_type=1,
        )


model = torch.compile(
    SituGluGroupQuantModel().npu(), backend=torchair.get_npu_backend(), dynamic=False
)
y, y_scale = model(x, group_index)
torch.npu.synchronize()
print(y.shape, y_scale.shape, y.dtype, y_scale.dtype)
# torch.Size([4096, 1536]) torch.Size([4096, 48, 1]) torch.uint8 torch.float32
