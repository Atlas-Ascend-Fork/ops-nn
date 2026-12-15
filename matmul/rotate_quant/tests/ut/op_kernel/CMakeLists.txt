# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# Build each dtype combination from the production entry with a distinct symbol.
# AddOpTestCase creates one tiling and source-copy target per operator and SoC.
foreach(soc IN ITEMS Ascend960DT Ascend960PR)
    string(TOLOWER "${soc}" soc_lower)
    if(NOT soc_lower IN_LIST ASCEND_COMPUTE_UNIT)
        continue()
    endif()
    if(TARGET tikicpulib::${soc_lower})
        set(rotate_quant_soc "${soc_lower}")
        break()
    elseif(TARGET tikicpulib::${soc})
        set(rotate_quant_soc "${soc}")
        break()
    endif()
    message(WARNING "RotateQuant kernel UT requires a tikicpulib target for ${soc}.")
endforeach()
if(NOT DEFINED rotate_quant_soc)
    return()
endif()

AddOpTestCase(rotate_quant "${rotate_quant_soc}" "" MULTI_KERNEL_TARGET)
set(base_target opkernel_test_rotate_quant_apt_arch35)
if(TARGET ${base_target})
    function(rotate_quant_dtype_ut name x y scale)
        set(target "${base_target}_${name}")
        if(name STREQUAL "Bf16HiF4")
            set(target "${base_target}")
        else()
            add_library(${target} OBJECT arch35/test_rotate_quant_apt_arch35.cpp)
            foreach(prop COMPILE_OPTIONS INCLUDE_DIRECTORIES LINK_LIBRARIES)
                get_target_property(value ${base_target} ${prop})
                if(value)
                    set_property(TARGET ${target} PROPERTY ${prop} "${value}")
                endif()
            endforeach()
            get_target_property(deps ${base_target} MANUALLY_ADDED_DEPENDENCIES)
            add_dependencies(${target} ${deps})
            set_property(GLOBAL APPEND PROPERTY OPKERNEL_OBJECT_LIBS ${target})
        endif()
        target_compile_definitions(${target} PRIVATE DTYPE_X=${x} DTYPE_Y=${y} DTYPE_SCALE=${scale}
            RQ_UT_ENTRY=rotate_quant_ut_${name} RQ_UT_SUITE=RotateQuant${name})
    endfunction()
    rotate_quant_dtype_ut(Bf16HiF4 bfloat16_t hifloat4x2_t float)
    rotate_quant_dtype_ut(Fp16HiF4 half hifloat4x2_t float)
    rotate_quant_dtype_ut(Bf16MxFp4 bfloat16_t fp4x2_e2m1_t fp8_e8m0_t)
    rotate_quant_dtype_ut(Fp16MxFp4 half fp4x2_e2m1_t fp8_e8m0_t)
    rotate_quant_dtype_ut(Bf16E4M3 bfloat16_t fp8_e4m3fn_t fp8_e8m0_t)
    rotate_quant_dtype_ut(Fp16E5M2 half fp8_e5m2_t fp8_e8m0_t)
endif()
