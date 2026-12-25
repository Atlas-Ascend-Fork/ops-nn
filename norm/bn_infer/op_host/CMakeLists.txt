# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(SUPPORT_COMPUTE_UNIT "dav_3510" "dav_9201" "dav_9202")
set(SUPPORT_TILING_DIR "arch35" "arch35" "arch35")

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
                    OPTYPE bn_infer ACLNNTYPE aclnn_exclude
                    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR}
                    DISABLE_IN_OPP TRUE DEPENDENCIES norm_common)

# The dynamic wrapper is generated only for targets that register BNInfer.
# SUPPORT_COMPUTE_UNIT uses npuArch names, so convert the current build SoC to npuArch before matching.
set(_bn_infer_supported_target FALSE)
foreach(_unit IN LISTS ASCEND_COMPUTE_UNIT)
    get_npu_arch_by_soc_version("${_unit}" _unit_arch)
    if(NOT _unit_arch)
        string(TOLOWER "${_unit}" _unit_arch)
    endif()
    if("${_unit_arch}" IN_LIST SUPPORT_COMPUTE_UNIT)
        set(_bn_infer_supported_target TRUE)
        break()
    endif()
endforeach()

if(ENABLE_PACKAGE AND ENABLE_CUSTOM AND NOT OPS_NN_PRIVATE_DEPENDENCY AND _bn_infer_supported_target)
    set(_bn_infer_compat_dir "${CMAKE_CURRENT_BINARY_DIR}/bn_infer_compat")
    file(MAKE_DIRECTORY "${_bn_infer_compat_dir}/impl/dynamic")
    file(WRITE "${_bn_infer_compat_dir}/impl/__init__.py" "'''\nBNInfer compatibility package.\n'''\n")
    file(WRITE "${_bn_infer_compat_dir}/impl/dynamic/__init__.py" "'''\nBNInfer dynamic compatibility package.\n'''\n")

    install(FILES
        "${_bn_infer_compat_dir}/impl/__init__.py"
        DESTINATION "packages/vendors/bn_infer_nn/op_impl/ai_core/tbe/bn_infer_nn_impl/impl"
    )
    install(FILES
        "${_bn_infer_compat_dir}/impl/dynamic/__init__.py"
        "${CMAKE_BINARY_DIR}/tbe/dynamic/bn_infer.py"
        DESTINATION "packages/vendors/bn_infer_nn/op_impl/ai_core/tbe/bn_infer_nn_impl/impl/dynamic"
    )
endif()
