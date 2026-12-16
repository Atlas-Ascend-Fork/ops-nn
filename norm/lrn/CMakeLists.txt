# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# PyPTO 内核（op_kernel/lrn.py 与 op_host/arch35 的 tiling）仅支持 ascend950。
# exact 950 构建走完整 PyPTO 路径；其余单 soc 构建（如 ascend910b）保持原来的 host
# 编译行为（def/infershape/op_graph/framework），但不收集 tiling；ascend350 及多 soc
# 组合直接跳过，沿用 CANN 内置 LRN 实现。
#
# 350 特有问题：
#   1) ascend350 与 ascend950 同属 dav_3510，若带 COMPUTE_UNIT/TILING_DIR 调用
#      add_all_modules_sources，arch35 tiling 会被按 arch 匹配收集，而 PyPTO codegen
#      头文件只在 950 生成，lrn_tiling.cpp 会因找不到生成头而编译失败；
#   2) 多 soc 列表（如 ascend950;ascend350）下 enable_pypto_kernel 会逐 soc 执行
#      codegen，350 无 arch 映射会直接报错。
# 因此 350 不调用 add_all_modules_sources；非 350 的单 soc 不传 COMPUTE_UNIT/TILING_DIR，
# 只编平台中立的 host 源，既保持 910b 原有行为，也不会误收 arch35 tiling。
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950")
    require_pypto_pro(lrn)
    enable_pypto_kernel(lrn)
    # tiling 位于 op_host/arch35；kernel（lrn.py）保留在 op_kernel 根目录——
    # enable_pypto_kernel 的 codegen 与 opc 交付路径均按根目录定位
    add_all_modules_sources(OPTYPE lrn ACLNNTYPE aclnn_exclude
                            COMPUTE_UNIT ascend950 TILING_DIR arch35)
endif()
