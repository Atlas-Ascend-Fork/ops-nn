# Copyright (c) 2026 dhltat.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.16)
project(quant_batch_matmul_int8_experiment_example LANGUAGES CXX)
find_path(ACL_INCLUDE_DIR acl/acl.h HINTS "$ENV{ASCEND_HOME_PATH}/include" REQUIRED)
find_library(ACL_LIBRARY ascendcl HINTS "$ENV{ASCEND_HOME_PATH}/lib64" REQUIRED)
find_library(ACL_COMPILER_LIBRARY acl_op_compiler HINTS "$ENV{ASCEND_HOME_PATH}/lib64" REQUIRED)
add_executable(test_aclop_quant_batch_matmul_int8_experiment test_aclop_quant_batch_matmul_int8_experiment.cpp)
target_compile_features(test_aclop_quant_batch_matmul_int8_experiment PRIVATE cxx_std_17)
target_include_directories(test_aclop_quant_batch_matmul_int8_experiment PRIVATE "${ACL_INCLUDE_DIR}")
target_link_libraries(test_aclop_quant_batch_matmul_int8_experiment PRIVATE "${ACL_LIBRARY}" "${ACL_COMPILER_LIBRARY}")
