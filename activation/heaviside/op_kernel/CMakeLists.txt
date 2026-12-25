# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_kernel_sources(
    KERNEL_SRC heaviside.cpp
    # 注册面与 def 一致：910b/910_93/kirin 为单成员 SoC 保留 SoC 写法，regbase 三架构按 npuArch
    COMPUTE_UNITS ascend910b ascend910_93 kirinx90 kirin9030 dav_3510 dav_9201 dav_9202
    AUTO_SYNC false
)
