/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NORMALIZE_BBOX_TEST_TILING_DEF_H
#define NORMALIZE_BBOX_TEST_TILING_DEF_H

#define GET_TILING_DATA_WITH_STRUCT(tilingType, tilingData, tilingPtr) \
    const tilingType& tilingData = *reinterpret_cast<const tilingType*>(tilingPtr)

#endif // NORMALIZE_BBOX_TEST_TILING_DEF_H
