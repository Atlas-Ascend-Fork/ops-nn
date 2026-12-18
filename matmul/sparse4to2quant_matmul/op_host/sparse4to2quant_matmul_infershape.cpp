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
 * \file sparse4to2quant_matmul_infershape.cpp
 * \brief
 */
#include "sparse4to2quant_matmul_host_utils.h"
#include "common/op_host/matmul_common_infershape.h"

namespace {
constexpr size_t ND_DIM_NUM = 2UL;
constexpr int64_t UNKNOWN_DIM_NUM = -2L;
constexpr int64_t UNKNOWN_DIM = -1L;

static bool CheckInnerDimensions(const char* opName, int64_t xKDim, int64_t weightKDim)
{
    if (xKDim == UNKNOWN_DIM || weightKDim == UNKNOWN_DIM) {
        return true;
    }
    OP_CHECK_IF(!Sparse4to2QuantMatmulHostUtils::IsValidK(xKDim),
                CUBE_INNER_ERR_REPORT(opName, "The k of x must be in [1, 65535], but got %ld.", xKDim), return false);
    OP_CHECK_IF(!Sparse4to2QuantMatmulHostUtils::IsValidCompressedK(weightKDim),
                CUBE_INNER_ERR_REPORT(
                    opName, "The k of sparseWeight must be a multiple of 4 in [4, 32768], but got %ld.", weightKDim),
                return false);
    const int64_t expectedWeightK = Sparse4to2QuantMatmulHostUtils::CompressedK(xKDim);
    OP_CHECK_IF(weightKDim != expectedWeightK,
                CUBE_INNER_ERR_REPORT(opName,
                                      "Invalid k of sparseWeight. For k of x = %ld, "
                                      "expected %ld but got %ld.",
                                      xKDim, expectedWeightK, weightKDim),
                return false);
    return true;
}

static ge::graphStatus InferShapeForSparse4to2QuantMatmul(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, CUBE_INNER_ERR_REPORT("Sparse4to2QuantMatmul", "Context of infershape is null"),
                return ge::GRAPH_FAILED);
    auto xShape = context->GetInputShape(0);
    auto weightShape = context->GetInputShape(1);
    auto yShape = context->GetOutputShape(0);
    auto opName = context->GetNodeName();

    OP_CHECK_IF(xShape == nullptr || weightShape == nullptr || yShape == nullptr,
                CUBE_INNER_ERR_REPORT(opName, "[InferShape] shape is null"), return ge::GRAPH_FAILED);

    if (Ops::NN::CheckIsUnknownDimNum(*xShape) || Ops::NN::CheckIsUnknownDimNum(*weightShape)) {
        yShape->SetDimNum(1);
        yShape->SetDim(0, UNKNOWN_DIM_NUM);
        return ge::GRAPH_SUCCESS;
    }
    if (xShape->GetDimNum() != ND_DIM_NUM || weightShape->GetDimNum() != ND_DIM_NUM) {
        CUBE_INNER_ERR_REPORT(opName, "Input x and sparseWeight must be 2D, got ranks %zu and %zu.",
                              xShape->GetDimNum(), weightShape->GetDimNum());
        return ge::GRAPH_FAILED;
    }
    if (!CheckInnerDimensions(opName, xShape->GetDim(1), weightShape->GetDim(1))) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(opName, "Input xShape: %s, weightShape: %s", Ops::Base::ToString(*xShape).c_str(),
            Ops::Base::ToString(*weightShape).c_str());
    yShape->SetDimNum(0);
    yShape->AppendDim(xShape->GetDim(0));
    yShape->AppendDim(weightShape->GetDim(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Sparse4to2QuantMatmul).InferShape(InferShapeForSparse4to2QuantMatmul);

} // namespace
