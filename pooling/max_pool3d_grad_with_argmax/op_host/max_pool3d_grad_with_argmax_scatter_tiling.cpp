/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_with_argmax_scatter_tiling.cpp
 * \brief
 */
#include "log/log.h"
#include <iostream>
#include "max_pool3d_grad_with_argmax_tiling.h"
#include "../../pool_3d_common/op_host/arch22/max_pool3d_grad_tiling_common.h"

namespace optiling {
ge::graphStatus MaxPool3DGradWithArgmaxScatterTiling::GetShapeAttrsInfo()
{
    auto ret = MaxPool3DGradWithArgmaxTilingBase::GetShapeAttrsInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    maxPoolGradParams.ncRound = 0UL;
    maxPoolGradParams.ncRoundTail = 0UL;
    maxPoolGradParams.totalRound = 0UL;
    return ge::GRAPH_SUCCESS;
}

bool MaxPool3DGradWithArgmaxScatterTiling::IsCapable() { return true; }

bool MaxPool3DGradWithArgmaxScatterTiling::SetScatterTilingParams()
{
    return CalculateScatterTilingParams(maxPoolGradParams, maxPoolGradParams.doDim, maxPoolGradParams.hoDim,
                                        maxPoolGradParams.woDim, maxPoolGradParams.xDtypeSize,
                                        maxPoolGradParams.indexDtypeSize, MAX_BLOCK_COUNT, BLOCK_SIZE);
}

void MaxPool3DGradWithArgmaxScatterTiling::SetOtherTilingParams()
{
    SetCntTailTilingParams();

    CalculateRoundParams(maxPoolGradParams, maxPoolGradParams.isOverLap, maxPoolGradParams.diDim,
                         maxPoolGradParams.hiDim, maxPoolGradParams.wiDim);
}

void MaxPool3DGradWithArgmaxScatterTiling::SetScatterTilingData()
{
    SetScatterTilingDataCommon(tilingData, maxPoolGradParams);
}

void MaxPool3DGradWithArgmaxScatterTiling::PrintScatterTilingData()
{
    PrintScatterTilingDataCommon(context_->GetNodeName(), tilingData);
}

ge::graphStatus MaxPool3DGradWithArgmaxScatterTiling::DoOpTiling()
{
    bool res = SetScatterTilingParams();
    OP_CHECK_IF(
        !res,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "y, x",
            ("[" + std::to_string(maxPoolGradParams.doDim) + ", " + std::to_string(maxPoolGradParams.hoDim) + ", " +
             std::to_string(maxPoolGradParams.woDim) + "], [" + std::to_string(maxPoolGradParams.diDim) + ", " +
             std::to_string(maxPoolGradParams.hiDim) + ", " + std::to_string(maxPoolGradParams.wiDim) + "]")
                .c_str(),
            ("The working buffers for one output element exceed the UB capacity (" +
             std::to_string(maxPoolGradParams.maxUbSize) +
             " bytes). Please reduce the kernel size or the output size, or use a smaller data type.")
                .c_str()),
        return ge::GRAPH_FAILED);
    maxPoolGradParams.tilingType = TILING_TYPE_SCATTER;
    SetOtherTilingParams();
    SetBaseTilingData();
    SetScatterTilingData();
    PrintTilingData();
    PrintScatterTilingData();

    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPool3DGradWithArgmax", MaxPool3DGradWithArgmaxScatterTiling, 16);

} // namespace optiling
