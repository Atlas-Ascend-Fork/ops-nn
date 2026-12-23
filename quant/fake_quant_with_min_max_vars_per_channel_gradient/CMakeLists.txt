# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
add_all_modules_sources(
    OPTYPE fake_quant_with_min_max_vars_per_channel_gradient
    ACLNNTYPE aclnn_exclude
)

add_kernel_sources(
    KERNEL_SRC fake_quant_with_min_max_vars_per_channel_gradient.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
)
