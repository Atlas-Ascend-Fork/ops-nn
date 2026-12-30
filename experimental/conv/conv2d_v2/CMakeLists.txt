# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set(SUPPORT_COMPUTE_UNIT "ascend950")
set(SUPPORT_TILING_DIR "arch35")

add_modules_sources(
    HOSTNAME ${OPHOST_NAME}
    MODE PRIVATE
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE depthwise_conv1d
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DISABLE_IN_OPP TRUE)

# Share the stock L0 convolution dispatch and platform checks with the fallback.
set(conv_api_dir "${OPS_NN_DIR}/conv/convolution_forward/op_host/op_api")
target_sources(${OPHOST_NAME}_opapi_obj PRIVATE
    "${conv_api_dir}/convolution.cpp"
    "${conv_api_dir}/convolution_util.cpp")

# add_kernel_sources looks up the OpType by directory name, not by OPTYPE.
get_op_type_from_binary_json(
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/config/ascend950/depthwise_conv1d_binary.json"
    kernel_src_conv2d_v2_ascend950)
add_kernel_sources(
    KERNEL_SRC depthwise_conv1d.cpp
    COMPUTE_UNITS ascend950
    SIMPLIFIED_KEY 0)

# The API test runner preloads the math library. Build the remaining fallback
# helpers from source to avoid loading a second copy of the math operators.
if(ENABLE_TEST AND (OP_API_UT OR UT_TEST_ALL))
    set(matmul_api_dir "${OPS_NN_DIR}/matmul/common/op_host/op_api")
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE
        "${matmul_api_dir}/cube_util.cpp"
        "${matmul_api_dir}/matmul_util.cpp"
        "${matmul_api_dir}/batch_matmul_util.cpp"
        "${matmul_api_dir}/matmul.cpp"
        "${matmul_api_dir}/batch_matmul.cpp"
        "${matmul_api_dir}/matmul_v2tov3.cpp"
        "${matmul_api_dir}/fused_mat_mul.cpp"
        "${matmul_api_dir}/transpose_batch_mat_mul.cpp"
        "${OPS_NN_DIR}/conv/convolution_backward/op_api/convolutionbackward.cpp")
    target_link_libraries(intf_llt_pub_asan_cxx17 INTERFACE
        "$<$<STREQUAL:$<TARGET_PROPERTY:NAME>,${OPHOST_NAME}_opapi>:op_api_ut_common>"
        "$<$<STREQUAL:$<TARGET_PROPERTY:NAME>,${OPHOST_NAME}_opapi>:${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64/libopapi_math.so>")
elseif(ENABLE_CUSTOM AND NOT ENABLE_TEST)
    if(NOT TARGET cust_intf_pub)
        add_library(cust_intf_pub INTERFACE)
    endif()
    target_link_libraries(cust_intf_pub INTERFACE "$<$<STREQUAL:$<TARGET_PROPERTY:OUTPUT_NAME>,cust_opapi>:opapi>")
endif()

# The kernel packager uses the directory basename for both the binary config
# and the AscendC source path. Keep the public --ops selector unchanged.
if(NOT PREPROCESS_ONLY AND NOT ENABLE_TEST AND NOT OPS_NN_PRIVATE_DEPENDENCY)
    set(kernel_dir "${CMAKE_CURRENT_BINARY_DIR}/depthwise_conv1d")
    file(CREATE_LINK "${CMAKE_CURRENT_SOURCE_DIR}" "${kernel_dir}" SYMBOLIC)
    list(REMOVE_ITEM COMPILED_OP_DIRS "${CMAKE_CURRENT_SOURCE_DIR}")
    list(APPEND COMPILED_OP_DIRS "${kernel_dir}")
    set(COMPILED_OP_DIRS "${COMPILED_OP_DIRS}" CACHE STRING "Compiled Ops Dirs" FORCE)
    if((ENABLE_ASC_BUILD OR NO_FORCE) AND "conv2d_v2" IN_LIST ASCEND_OP_NAME)
        set(ASCEND_OP_NAME "${ASCEND_OP_NAME};depthwise_conv1d" PARENT_SCOPE)
    endif()
endif()
