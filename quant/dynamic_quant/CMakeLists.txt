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
    OPTYPE dynamic_quant
    ACLNNTYPE aclnn_exclude
    DEPENDENCIES dynamic_quant_v2
)

add_kernel_sources(
    KERNEL_SRC arch31/dynamic_quant.cpp
    COMPUTE_UNITS kirinx90 kirin9030
)

add_kernel_sources(
    KERNEL_SRC dynamic_quant_apt.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    OPTIONS "--cce-no-dcache-flush"
)

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(dynamic_quant "ascend910B1" "" "MULTI_KERNEL_TARGET")
endif()
