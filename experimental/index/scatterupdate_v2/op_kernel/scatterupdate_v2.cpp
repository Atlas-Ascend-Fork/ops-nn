/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Liang Yanglin <@liang-yanglin>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file scatterupdate_v2.cpp
 * \brief
 */

#include "scatterupdate_v2.h"

template <uint32_t schMode>
__global__ __aicore__ void scatterupdate_v2(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR xout, GM_ADDR workspace,
                                            GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ScatterupdateV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(ScatterupdateV2TilingData, tilingData, tiling);
    NsScatterupdateV2::ScatterupdateV2<DTYPE_INPUT, DTYPE_INDICES, DTYPE_UPDATES> op;
    op.Init(x, y, z, xout, &tilingData);
    op.Process();
}
