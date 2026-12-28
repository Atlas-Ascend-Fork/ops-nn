# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
if(UT_TEST_ALL OR OP_HOST_UT)
    # 门控按 NpuArch 判断当前构建芯片是否属于本算子注册的计算单元（dav_3510/dav_9201/dav_9202）。
    get_npu_arch_by_soc_version("${ASCEND_COMPUTE_UNIT}" lru_cache_v2_ut_arch)
    set(lru_cache_v2_tiling_archs dav_3510 dav_9201 dav_9202)
    if(lru_cache_v2_ut_arch IN_LIST lru_cache_v2_tiling_archs)
        add_modules_ut_sources(HOSTNAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
endif()
