# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# PyPTO kernel 仅支持 ascend950 与 ascend960dt：其余芯片不执行 codegen（pypto_codegen 的 soc→arch 映射只有这两项）。
# ascend350 与 ascend960pr 没有对应的 PyPTO arch，kernel 无法编译，因此不支持。
# 其余芯片（如 ascend910b）照常编译 host（def/infershape/op_graph/framework），tiling 因 arch 不匹配不编。
# ascend350 与 ascend950 同属 dav_3510，若继续走 add_all_modules_sources 会按 arch 误收 arch35 tiling，
# 而 PyPTO codegen 头文件只在 950 与 960dt 生成，lrn_grad_tiling.cpp 会因找不到生成头编译失败，因此 350 直接跳过。
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950" OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend960dt")
    require_pypto_pro(lrn_grad)
    enable_pypto_kernel(lrn_grad)
endif()

if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend350")
    return()
endif()

# 设置算子定义时支持的芯片类型
set(SUPPORT_COMPUTE_UNIT "ascend950" "ascend960dt")
# 设置每种芯片类型对应的tiling文件目录，即采用op_host目录下哪个文件夹下的tiling文件编译
set(SUPPORT_TILING_DIR "arch35" "arch35")
add_all_modules_sources(OPTYPE lrn_grad ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
                        TILING_DIR ${SUPPORT_TILING_DIR})
