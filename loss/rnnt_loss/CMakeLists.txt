# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
                    OPTYPE rnnt_loss ACLNNTYPE aclnn_exclude)

if((UT_TEST_ALL OR OP_HOST_UT) AND NOT OP_ONLY_COMPILE)
  add_modules_ut_sources(HOSTNAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE
                         DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_host)
endif()

if((UT_TEST_ALL OR OP_GRAPH_UT) AND NOT OP_ONLY_COMPILE)
  add_modules_ut_sources(HOSTNAME ${OP_GRAPH_MODULE_NAME} MODE PRIVATE
                         DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_graph)

  # Load the graph registration independently of the host-only UT registry.
  add_library(rnnt_loss_graph_registry_ut SHARED op_graph/rnnt_loss_graph_infer.cpp)
  target_include_directories(rnnt_loss_graph_registry_ut PRIVATE
                             ${ASCEND_DIR}/include ${ASCEND_DIR}/include/external)
  target_link_libraries(rnnt_loss_graph_registry_ut PRIVATE
                        intf_llt_pub_asan_cxx17 register graph exe_graph
                        -Wl,--whole-archive rt2_registry_static -Wl,--no-whole-archive -Wl,-Bsymbolic)
  target_compile_definitions(${OP_GRAPH_MODULE_NAME}_cases_obj PRIVATE
                             RNNT_LOSS_GRAPH_REGISTRY_SO="$<TARGET_FILE:rnnt_loss_graph_registry_ut>")
  add_dependencies(${OP_GRAPH_MODULE_NAME}_cases_obj rnnt_loss_graph_registry_ut)
endif()
