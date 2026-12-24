# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# PyPTO kernel integration: codegen must run before add_all_modules_sources and always runs as ascend950,
# because the pypto framework only maps ascend950 to arch 3510 and the arch35 family shares that one artifact.
# The soc gate mirrors the NpuArch registration in lrn_grad_def.cpp; A2/A3 have no PyPTO implementation.
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950" OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend350" OR
   "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend960dt" OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend960pr")
    require_pypto_pro(lrn_grad)
    set(_LRN_GRAD_SAVED_CU ${ASCEND_COMPUTE_UNIT})
    set(ASCEND_COMPUTE_UNIT "ascend950")
    enable_pypto_kernel(lrn_grad)
    set(ASCEND_COMPUTE_UNIT ${_LRN_GRAD_SAVED_CU})
    unset(_LRN_GRAD_SAVED_CU)
endif()

# Chip types supported by the operator definition
set(SUPPORT_COMPUTE_UNIT "dav_3510" "dav_9201" "dav_9202")
# Tiling file directory for each chip type, i.e. which folder under op_host provides the tiling files to build
set(SUPPORT_TILING_DIR "arch35" "arch35" "arch35")
add_all_modules_sources(OPTYPE lrn_grad ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
                        TILING_DIR ${SUPPORT_TILING_DIR})
