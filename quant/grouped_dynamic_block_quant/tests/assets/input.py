#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TTK input generator for GroupedDynamicBlockQuant.

TTK 默认随机生成器独立采样 group_list，会产出乱序、且末项不等于 M 轴长度的值；
而 kernel 与 golden 都要求 group_list 非降序、且末项等于输入 x 的 M 轴长度
（group_list_type=0 时为各组累计结束位置）。此处就地重建为合法输入，
保证 dump / golden / kernel 消费同一份数据。
"""

import numpy as np

__input__ = {
    "kernel": {
        "grouped_dynamic_block_quant": "grouped_dynamic_block_quant_input",
    },
}


def grouped_dynamic_block_quant_input(x, group_list, *, group_list_type=0, **kwargs):
    rows = int(x.shape[-2])
    group_num = int(group_list.shape[0])
    if group_num == 0 or rows == 0:
        return (x, group_list)

    ends = (np.arange(1, group_num + 1, dtype=np.int64) * rows) // group_num
    ends[-1] = rows
    if group_list_type == 1:
        ends = np.diff(np.concatenate(([0], ends)))
    group_list[:] = ends.astype(group_list.dtype, copy=False)
    return (x, group_list)
