# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set_property(SOURCE arch35/test_add_layer_norm_regbase.cpp APPEND PROPERTY
        COMPILE_DEFINITIONS ADD_LAYER_NORM_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/add_layer_norm_data")
    AddOpTestCase(add_layer_norm "ascend950pr_9599" "-DADD_LAYER_NORM_ARCH35_UT" MULTI_KERNEL_TARGET norm_common)
    AddOpTestCase(add_layer_norm "ascend910B1" "")
endif()
