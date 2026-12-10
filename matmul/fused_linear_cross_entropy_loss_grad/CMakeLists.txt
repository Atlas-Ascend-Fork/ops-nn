# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# Host sources: ascend910b/ascend910_93 tiling at op_host/ root, Ascend 950 tiling under op_host/op_tiling/arch35/
# (auto-collected recursively by the build system). DEPENDENCIES stays last.
add_all_modules_sources(
    ACLNNTYPE aclnn_exclude
    DEPENDENCIES mat_mul_v3
)

# Kernel sources: ascend910b/ascend910_93 use default root sources; Ascend 950 uses the isolated arch35/ source.
add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93
)

add_kernel_sources(
    KERNEL_SRC arch35/fused_linear_cross_entropy_loss_grad.cpp
    COMPUTE_UNITS ascend950
    SIMPLIFIED_KEY 1
)

# ascend910b/ascend910_93 kernel CPU-sim UT (standard path).
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(
        "ascend910B1"
        ""
    )
endif()
