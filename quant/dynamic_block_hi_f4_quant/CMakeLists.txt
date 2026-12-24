# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 设置算子定义时支持的芯片类型
set(SUPPORT_COMPUTE_UNIT "dav_9201" "dav_9202")
# 设置每种芯片类型对应的tiling文件目录，即采用op_host目录下哪个文件夹下的tiling文件编译
set(SUPPORT_TILING_DIR "arch35" "arch35")
add_all_modules_sources(
    OPTYPE dynamic_block_hi_f4_quant
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DISABLE_IN_OPP TRUE
)

add_kernel_sources(
    KERNEL_SRC dynamic_block_hi_f4_quant.cpp
    COMPUTE_UNITS dav_9201 dav_9202
)

# tiling UT 的平台信息按 ascend960dt 配置，ascend960pr 复用同一份 arch35 tiling，一并纳入
if((UT_TEST_ALL OR OP_HOST_UT) AND
   (ASCEND_COMPUTE_UNIT MATCHES "ascend960dt" OR ASCEND_COMPUTE_UNIT MATCHES "ascend960pr"))
    add_modules_ut_sources(
        HOSTNAME ${OP_TILING_MODULE_NAME}
        MODE PRIVATE
        DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_host/ascend960dt
    )
endif()

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(dynamic_block_hi_f4_quant "ascend960dt" "-DDTYPE_X=bfloat16_t -DDTYPE_Y=fp4x2_e1m2_t")
    AddOpTestCase(dynamic_block_hi_f4_quant "ascend960pr" "-DDTYPE_X=bfloat16_t -DDTYPE_Y=fp4x2_e1m2_t")
endif()
