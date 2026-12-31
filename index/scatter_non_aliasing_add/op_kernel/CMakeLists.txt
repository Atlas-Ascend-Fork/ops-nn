# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").

# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# A5(arch35): the scatter paths inherited from ScatterNdAdd write y with atomics
# (SetAtomicAdd / asc_atomic_add) and manage synchronization/cache themselves.
# AUTO_SYNC false and --cce-no-dcache-flush disable the compiler-inserted sync and
# the full dcache flush at kernel exit, which the atomic paths require.
add_kernel_sources(
    KERNEL_SRC arch35/scatter_non_aliasing_add.cpp
    COMPUTE_UNITS dav_3510 dav_9201 dav_9202
    IMPL_MODE high_precision,support_out_of_bound_index,optional
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush"
)
