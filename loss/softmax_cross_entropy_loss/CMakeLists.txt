# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 内核（op_kernel/softmax_cross_entropy_loss.py）与 tiling（op_host/arch35）仅覆盖 Ascend 950
# （def 仅注册 ascend950，kernel 显式 arch="a5"），二者与 PyPTO codegen 一并放在 950 门内：
# ascend350 等与 ascend950 同属 dav_3510 的 soc 若按 arch 匹配收进 arch35 tiling，会因 codegen
# 未执行而缺 SoftmaxCrossEntropyLossTilingKey_tilingkey.h（参考 ops-math math/pdist）。
# host（def/infershape）与 aclnn 接口在所有平台参与编译，使各平台算子包均带 aclnn 头文件
# （对齐仓内 swiglu_group 等仅 950 算子的接入方式）；非 950 平台不指定 COMPUTE_UNIT/TILING_DIR，
# 不收集 kernel 与 tiling，算子在这些平台上调用时按未注册处理。
#
# PyPTO算子接入两步（参照 examples/add_example_pypto，仅 950 生效）：
#   1) require_pypto_pro：环境中没有pypto_pro时告警并跳过本算子，避免configure失败
#   2) enable_pypto_kernel：configure阶段对op_kernel/softmax_cross_entropy_loss.py做codegen，
#      生成tiling/tilingkey头文件，其目录经 pypto_include_tiling_gen() 注入tiling目标的
#      include路径，由tiling源文件显式include；同时把本算子登记为PyPTO算子，
#      使其wrapper改为调用pypto_compile_op
# 注意 enable_pypto_kernel 必须在 add_all_modules_sources 之前调用
# 芯片判断使用 IN_LIST，ASCEND_COMPUTE_UNIT 为单值或列表时均适用
if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
    require_pypto_pro(softmax_cross_entropy_loss)
    enable_pypto_kernel(softmax_cross_entropy_loss)
    # tiling 位于 op_host/arch35（对齐仓内 arch35 布局）；kernel
    # （softmax_cross_entropy_loss.py）保留在 op_kernel 根目录——enable_pypto_kernel
    # 的 codegen 与 opc 交付路径均按根目录定位
    add_all_modules_sources(OPTYPE softmax_cross_entropy_loss ACLNNTYPE aclnn
                            COMPUTE_UNIT ascend950 TILING_DIR arch35)
else()
    # 非 950 平台：只收集 host 与 aclnn 接口，不带入 kernel 与 arch35 tiling
    add_all_modules_sources(OPTYPE softmax_cross_entropy_loss ACLNNTYPE aclnn)
endif()
if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT AND BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG AND NOT ENABLE_TEST)
    if(CMAKE_VERSION VERSION_LESS 3.19)
        message(FATAL_ERROR "SoftmaxCrossEntropyLoss compile adapter requires CMake 3.19 or later")
    endif()
    set_property(GLOBAL PROPERTY SCE_COMPILE_ADAPTER
                 "${CMAKE_CURRENT_SOURCE_DIR}/op_host/softmax_cross_entropy_loss_adapter.py")
    # The shared generator creates ascendc_impl_gen after operator subdirectories.
    # Attach this operator's adapter once the target exists, before OPC consumes it.
    function(softmax_cross_entropy_loss_attach_adapter)
        if(TARGET ascendc_impl_gen)
            get_property(adapter GLOBAL PROPERTY SCE_COMPILE_ADAPTER)
            set(wrapper "${CMAKE_BINARY_DIR}/tbe/dynamic/softmax_cross_entropy_loss.py")
            add_custom_command(TARGET ascendc_impl_gen POST_BUILD
                COMMAND ${ASCEND_PYTHON_EXECUTABLE} "${adapter}" "${wrapper}"
                VERBATIM)
            if(ENABLE_PACKAGE)
                install(FILES "${wrapper}" DESTINATION ${IMPL_DYNAMIC_INSTALL_DIR})
            endif()
        endif()
    endfunction()
    cmake_language(DEFER DIRECTORY "${OPS_NN_DIR}" CALL softmax_cross_entropy_loss_attach_adapter)
endif()
