# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# The operator-level add_all_modules_sources() also collects graph sources.
if(TARGET ${GRAPH_PLUGIN_NAME}_obj)
    get_target_property(graph_sources ${GRAPH_PLUGIN_NAME}_obj SOURCES)
endif()
if(NOT "${CMAKE_CURRENT_SOURCE_DIR}/batch_mat_mul_v3_graph_infer.cpp" IN_LIST graph_sources)
    add_graph_plugin_sources()
endif()
