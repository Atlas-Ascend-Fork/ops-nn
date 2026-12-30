# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_all_modules_sources(
    OPTYPE batch_mat_mul_v3
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ascend950
    TILING_DIR arch35
    DISABLE_IN_OPP TRUE
)

# The experimental build skips the upstream matmul operators. Supply their
# shape functions to the API test registry, reusing our local common helpers.
if(ENABLE_TEST AND (UT_TEST_ALL OR OP_API_UT))
    target_include_directories(${OP_API_MODULE_NAME}_cases_obj PRIVATE
        ${OPS_NN_DIR}/tests/ut/op_api/op_api_ut_common/inc)
    get_target_property(_bmm_infer_sources ${OPHOST_NAME}_infer_obj SOURCES)
    foreach(_op IN ITEMS batch_mat_mul_v2 mat_mul_v3 gemm_v3 fused_mat_mul transpose_batch_mat_mul)
        set(_source "${OPS_NN_DIR}/matmul/${_op}/op_host/${_op}_infershape.cpp")
        if(NOT _source IN_LIST _bmm_infer_sources)
            target_sources(${OPHOST_NAME}_infer_obj PRIVATE "${_source}")
        endif()
    endforeach()
endif()

add_kernel_sources(
    KERNEL_SRC arch35/batch_mat_mul_v3.cpp
    COMPUTE_UNITS ascend950
    SIMPLIFIED_KEY None
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush" "-DENABLE_CV_COMM_VIA_SSBUF=true"
)
