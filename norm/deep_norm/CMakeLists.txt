# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/
set(SUPPORT_COMPUTE_UNIT "ascend910b" "ascend910_93" "ascend310p" "kirinx90" "kirin9030" "dav_3510" "dav_9201" "dav_9202")
set(SUPPORT_TILING_DIR "arch22" "arch22" "arch22" "arch22" "arch22" "arch35" "arch35" "arch35")

add_all_modules_sources(
    OPTYPE deep_norm
    ACLNNTYPE aclnn
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DISABLE_IN_OPP TRUE
    DEPENDENCIES norm_common
)

add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93 ascend310p kirinx90 kirin9030
)

add_kernel_sources(
    KERNEL_SRC arch35/deep_norm.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    AUTO_SYNC false
)

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(deep_norm "ascend910B1" "" )
    AddOpTestCase(deep_norm "ascend950pr_9599" "-DDEEP_NORM_ARCH35_KERNEL_UT" MULTI_KERNEL_TARGET norm_common)
    if(TARGET ascendc_kernel_ut_src_copy_deep_norm)
        if(NOT TARGET norm_common_ut_src_copy)
            add_custom_target(norm_common_ut_src_copy
                COMMAND ${CMAKE_COMMAND} -E copy_directory
                    ${PROJECT_SOURCE_DIR}/norm/norm_common/op_kernel
                    ${CMAKE_BINARY_DIR}/tbe/ascendc/norm_common
            )
        endif()
        add_dependencies(ascendc_kernel_ut_src_copy_deep_norm norm_common_ut_src_copy)
    endif()
endif()
