# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
if((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(hinge_embedding_loss_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/hinge_embedding_loss_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/hinge_embedding_loss_infershape.cpp
    )
    AddOpTestCase(hinge_embedding_loss "ascend910B1"
        "-DDTYPE_INPUT=float -DDTYPE_TARGET=float -DDTYPE_LOSS=float"
        "${hinge_embedding_loss_tiling_files}")

    if(TARGET opkernel_hinge_embedding_loss)
        set(compare_test "${PROJECT_SOURCE_DIR}/experimental/loss/gaussian_nll_loss/tests/ut/test_loss_compare_data.py")
        set(compare_stamp "${CMAKE_CURRENT_BINARY_DIR}/hinge_embedding_loss_compare.stamp")
        add_custom_command(OUTPUT "${compare_stamp}"
            COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${compare_test}" LossCompareTest.test_hinge_embedding_loss
            COMMAND "${CMAKE_COMMAND}" -E touch "${compare_stamp}"
            DEPENDS "${compare_test}" "${CMAKE_CURRENT_SOURCE_DIR}/hinge_embedding_loss_data/compare_data.py"
            COMMENT "Checking hinge_embedding_loss comparison script"
            VERBATIM)
        add_custom_target(check_hinge_embedding_loss_compare_data DEPENDS "${compare_stamp}")
        add_dependencies(opkernel_hinge_embedding_loss check_hinge_embedding_loss_compare_data)
    endif()
endif()
