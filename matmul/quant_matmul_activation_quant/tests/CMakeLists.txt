# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE AND ASCEND_COMPUTE_UNIT STREQUAL "ascend960dt")
    if(NOT TARGET tikicpulib::ascend960dt)
        foreach(qmmaq_cpu_soc IN ITEMS ascend960DT_968B7 Ascend960DT_968B7 ascend960dt_968b7
                                       ascend960DT_96887 Ascend960DT_96887)
            if(TARGET tikicpulib::${qmmaq_cpu_soc})
                # The shared UT executable also links this target from outside the operator directory.
                add_library(tikicpulib::ascend960dt INTERFACE IMPORTED GLOBAL)
                target_link_libraries(tikicpulib::ascend960dt INTERFACE tikicpulib::${qmmaq_cpu_soc})
                break()
            endif()
        endforeach()
    endif()

    AddOpTestCase(
        "ascend960dt"
        "-DQMMAQ_UT_DAV9201=1"
        quant_batch_matmul_v3
        UT_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ut/op_kernel"
        MULTI_KERNEL_TARGET
    )

    set(qmmaq_kernel_ut opkernel_test_quant_matmul_activation_quant)
    if(TARGET ${qmmaq_kernel_ut})
        set(qmmaq_tensor_ut_dir "${OPTENSOR_SOURCE_PATH}/tests/ut/op_kernel")
        target_include_directories(${qmmaq_kernel_ut} BEFORE PRIVATE "${qmmaq_tensor_ut_dir}")
        target_sources(${qmmaq_kernel_ut} PRIVATE "${qmmaq_tensor_ut_dir}/k3_pvwrap.cpp")
    endif()
endif()
