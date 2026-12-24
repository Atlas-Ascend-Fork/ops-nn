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
    set(gaussian_nll_loss_grad_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/gaussian_nll_loss_grad_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/gaussian_nll_loss_grad_infershape.cpp
    )
    AddOpTestCase(gaussian_nll_loss_grad "ascend910B1"
        "-DDTYPE_GRADOUTPUT=float -DDTYPE_INPUT=float -DDTYPE_TARGET=float -DDTYPE_VAR=float -DDTYPE_GRADINPUT=float -DDTYPE_GRADVAR=float"
        "${gaussian_nll_loss_grad_tiling_files}")

    if(TARGET opkernel_gaussian_nll_loss_grad)
        set(compare_test "${PROJECT_SOURCE_DIR}/experimental/loss/gaussian_nll_loss/tests/ut/test_loss_compare_data.py")
        set(compare_stamp "${CMAKE_CURRENT_BINARY_DIR}/gaussian_nll_loss_grad_compare.stamp")
        add_custom_command(OUTPUT "${compare_stamp}"
            COMMAND "${ASCEND_PYTHON_EXECUTABLE}" "${compare_test}"
                LossCompareTest.test_grad_input LossCompareTest.test_grad_var
            COMMAND "${CMAKE_COMMAND}" -E touch "${compare_stamp}"
            DEPENDS "${compare_test}" "${CMAKE_CURRENT_SOURCE_DIR}/gaussian_nll_loss_grad_data/compare_data.py"
            COMMENT "Checking gaussian_nll_loss_grad comparison script"
            VERBATIM)
        add_custom_target(check_gaussian_nll_loss_grad_compare_data DEPENDS "${compare_stamp}")
        add_dependencies(opkernel_gaussian_nll_loss_grad check_gaussian_nll_loss_grad_compare_data)
    endif()
endif()
