# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 设置算子定义时支持的芯片类型
set(SUPPORT_COMPUTE_UNIT "dav_3510" "dav_9201" "dav_9202")
# 设置每种芯片类型对应的tiling文件目录，即采用op_host目录下哪个文件夹下的tiling文件编译
set(SUPPORT_TILING_DIR "arch35" "arch35" "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE avg_pool3_d_grad ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DEPENDENCIES avg_pool3_d convolution_backward pool_3d_common)

# A5/A6 均使用 op_kernel/avg_pool3_d_grad.cpp（内部按架构引入 arch35 实现）作为 kernel 入口
# A5 使用默认编译选项；A6 额外开启 long-scbz/jump-expand 等选项
add_kernel_sources(
    KERNEL_SRC avg_pool3_d_grad.cpp
    COMPUTE_UNITS dav_3510
)

add_kernel_sources(
    COMPUTE_UNITS dav_9201 dav_9202
    OPTIONS "--cce-no-dcache-flush" "--cce-long-scbz=true" "-mllvm --cce-aicore-jump-expand=false"
)
