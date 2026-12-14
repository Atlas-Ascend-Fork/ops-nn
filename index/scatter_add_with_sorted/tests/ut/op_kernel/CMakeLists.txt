# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(scatter_add_with_sorted "ascend910B1" "")
    # TODO: 950 kernel 入口为 C++ 模板函数，UT 的 extern "C" 声明无法链接
    # 需在 kernel cpp 尾部添加显式实例化后启用
    # AddOpTestCase(scatter_add_with_sorted "ascend950pr_9599" "-DDTYPE_VAR=float -DDTYPE_SORTED_INDEX=int32_t")
endif()
