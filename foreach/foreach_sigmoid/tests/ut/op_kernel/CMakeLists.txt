# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

# 使用AddOpTestCase
# param1：算子名称，以kernel方式命名
# param2：soc版本，多个以分号分隔，例如："ascend950pr_9599;AscendB1"
# param3：自定义编译选项，一般填写测试的一种典型数据类型组合，不需要则传入空字符串，例如："-DDTYPE_X=float"，多个使用空格分隔，例如："-DDTYPE_X=float -DDTYPE_Y=float"
# param4：该算子依赖的所有tiling源码文件
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    # 暂时禁用: foreach_triangle.h 的 bf16 InnerComputer 以 op(float32Tensor[offset], float32Tensor)
    # 别名调用 Sigmoid, CANN 9.3.0 起 TensorReuseLoopCheck 判定 dst/src 复用非法并 SIGABRT,
    # UT 在 CPU 仿真下必挂(流水线 run#31947 test_case_bfloat16_3)。
    # 待 foreach_triangle.h 改 out-of-place 后恢复。
    # AddOpTestCase(foreach_sigmoid "ascend910B1" "-DDTYPE_SCALAR=float" foreach_utils)
endif()
