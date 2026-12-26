# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set(SUPPORT_COMPUTE_UNIT "ascend910_93" "ascend910b" "kirinx90" "kirin9030" "dav_3510" "dav_9201" "dav_9202")
set(SUPPORT_TILING_DIR "arch22" "arch22" "arch22" "arch22" "arch35" "arch35" "arch35")

add_all_modules_sources(
    OPTYPE foreach_minimum_scalar
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DEPENDENCIES foreach_utils
)
# Add foreach_utils include directory for contiguous helper
get_filename_component(FOREACH_UTILS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../foreach_utils ABSOLUTE)
target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE ${FOREACH_UTILS_DIR}/op_host)

add_kernel_sources(
    COMPUTE_UNITS ascend910b kirinx90 kirin9030 ascend910_93
    AUTO_SYNC false
)

add_kernel_sources(
    KERNEL_SRC arch35/foreach_minimum_scalar.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    AUTO_SYNC false
)

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(foreach_minimum_scalar "ascend910B1" "-DDTYPE_SCALAR=float" foreach_utils)
endif()
