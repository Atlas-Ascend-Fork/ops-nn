/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_multi_conv2d_tiling_repo.cpp
 * \brief fused_multi_conv2d 知识库注册:匹配键的 JSON 序列化与 tilingData 反射类工厂。
 * 注册宏产生全局对象,全算子仅此一处,禁止在其他编译单元重复注册。
 */

#include "fused_multi_conv2d_tiling_repo.h"

namespace tuningtiling {

DECLARE_STRUCT_RELATE_WITH_OP_V2(FusedMultiConv2d, FusedMultiConv2dInputArgs, xDtype, fDtype, yDtype, xN, xC, xH, xW,
                                 cout1, cout2, kh1, kw1, kh2, kw2, strideH1, strideW1, strideH2, strideW2, padTop1,
                                 padBottom1, padLeft1, padRight1, padTop2, padBottom2, padLeft2, padRight2, groups1,
                                 groups2, biasFlag1, biasFlag2, reluFlag1, reluFlag2);

REGISTER_TUNING_TILING_CLASS(FusedMultiConv2d, FusedMultiConv2dTunnerTiling);

} // namespace tuningtiling
