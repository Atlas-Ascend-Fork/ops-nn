# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(UT_TEST_ALL OR OP_GRAPH_UT)
    add_modules_ut_sources(HOSTNAME ${OP_GRAPH_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    # op_graph 单独构建（-u --opgraph）时 tests/ut/common 不参与编译，按需编入 InferShapeContextFaker 实现
    if(TARGET ${OP_GRAPH_MODULE_NAME}_cases_obj)
        target_sources(${OP_GRAPH_MODULE_NAME}_cases_obj PRIVATE
            ${CMAKE_SOURCE_DIR}/tests/ut/common/infer_shape_context_faker.cpp)
    endif()
    # InferShape/InferDataType 实现位于 op_graph/gemma_rms_norm_graph_infer.cpp（graph plugin），单独编成 so
    # 供 UT 以 OpImplSpaceRegistryV2 加载（与 index 的 op_graph UT 同法）
    add_library(gemma_rms_norm_graph_registry_ut SHARED
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_graph/gemma_rms_norm_graph_infer.cpp)
    # include 与 op_graph UT 的 cases_obj 保持一致（graph_infer.cpp 依赖 opbase 的 log/log.h、base/err_msg.h 等），
    # 并链入含 op_common/log 实现的 opbase_util_objs，保证 REPORT_*_ERR_MSG 的符号在 so 内有定义
    target_include_directories(gemma_rms_norm_graph_registry_ut PRIVATE
        ${OPBASE_INC_DIRS}
        ${PROJECT_SOURCE_DIR}/common/inc/op_graph
        ${PROJECT_SOURCE_DIR}/common/inc
        ${ASCEND_DIR}/include
        ${ASCEND_DIR}/include/external
        ${ASCEND_DIR}/include/exe_graph
        ${ASCEND_DIR}/include/base/context_builder
        ${ASCEND_DIR}/include/ge/)
    target_link_libraries(gemma_rms_norm_graph_registry_ut PRIVATE
        $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17> register graph exe_graph
        $<$<TARGET_EXISTS:opbase_util_objs>:$<TARGET_OBJECTS:opbase_util_objs>>
        -Wl,--whole-archive rt2_registry_static -Wl,--no-whole-archive -Wl,-Bsymbolic)
    target_compile_definitions(${OP_GRAPH_MODULE_NAME}_cases_obj PRIVATE
        GEMMA_RMS_NORM_GRAPH_REGISTRY_SO="$<TARGET_FILE:gemma_rms_norm_graph_registry_ut>")
    add_dependencies(${OP_GRAPH_MODULE_NAME}_cases_obj gemma_rms_norm_graph_registry_ut)
endif()
