/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file matmul_fp32_infershape.cpp
 * \brief InferShape for MatmulFp32: y = [M, N] derived from x1/x2 with transpose attrs
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr size_t MATMUL_FP32_MIN_DIM_NUM = 2; // x1/x2 至少二维：[M, K] x [K, N]
static constexpr size_t IDX_A = 0;                   // x1
static constexpr size_t IDX_B = 1;                   // x2
static constexpr size_t IDX_BIAS = 2;                // bias（可选，1-D [N]）
static constexpr size_t IDX_Y = 0;                   // y
static constexpr size_t ATTR_TRANS_X1 = 0;           // transpose_x1
static constexpr size_t ATTR_TRANS_X2 = 1;           // transpose_x2

static ge::graphStatus InferShapeMatmulFp32(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeMatmulFp32");
    const gert::Shape* x1Shape = context->GetInputShape(IDX_A);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    const gert::Shape* x2Shape = context->GetInputShape(IDX_B);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);
    if (x1Shape->GetDimNum() != MATMUL_FP32_MIN_DIM_NUM || x2Shape->GetDimNum() != MATMUL_FP32_MIN_DIM_NUM) {
        OP_LOGE(context->GetNodeName(), "MatmulFp32 supports 2-D inputs only, got x1=%zu, x2=%zu dims",
                x1Shape->GetDimNum(), x2Shape->GetDimNum());
        return ge::GRAPH_FAILED;
    }

    bool transposeX1 = false;
    bool transposeX2 = false;
    const auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const bool* t1 = attrs->GetAttrPointer<bool>(ATTR_TRANS_X1);
        if (t1 != nullptr) {
            transposeX1 = *t1;
        }
        const bool* t2 = attrs->GetAttrPointer<bool>(ATTR_TRANS_X2);
        if (t2 != nullptr) {
            transposeX2 = *t2;
        }
    }

    // x1: [M, K]（transpose_x1 时为 [K, M]）；x2: [K, N]（transpose_x2 时为 [N, K]）
    const int64_t k1 = transposeX1 ? x1Shape->GetDim(x1Shape->GetDimNum() - MATMUL_FP32_MIN_DIM_NUM) :
                                     x1Shape->GetDim(x1Shape->GetDimNum() - 1);
    const int64_t k2 = transposeX2 ? x2Shape->GetDim(x2Shape->GetDimNum() - 1) :
                                     x2Shape->GetDim(x2Shape->GetDimNum() - MATMUL_FP32_MIN_DIM_NUM);
    if (k1 != k2) {
        OP_LOGE(context->GetNodeName(), "K mismatch: x1 K=%ld (transpose_x1=%d), x2 K=%ld (transpose_x2=%d)", k1,
                static_cast<int>(transposeX1), k2, static_cast<int>(transposeX2));
        return ge::GRAPH_FAILED;
    }

    const int64_t mDim = transposeX1 ? x1Shape->GetDim(x1Shape->GetDimNum() - 1) :
                                       x1Shape->GetDim(x1Shape->GetDimNum() - MATMUL_FP32_MIN_DIM_NUM);
    const int64_t nDim = transposeX2 ? x2Shape->GetDim(x2Shape->GetDimNum() - MATMUL_FP32_MIN_DIM_NUM) :
                                       x2Shape->GetDim(x2Shape->GetDimNum() - 1);

    // bias 为可选输入，1-D [N]（见 README）；提供时须与 N 对齐
    const gert::Shape* biasShape = context->GetOptionalInputShape(IDX_BIAS);
    if (biasShape != nullptr && (biasShape->GetDimNum() != 1 || biasShape->GetDim(0) != nDim)) {
        OP_LOGE(context->GetNodeName(), "bias must be 1-D [N=%ld], got dim_num=%zu, dim0=%ld", nDim,
                biasShape->GetDimNum(), biasShape->GetDimNum() > 0 ? biasShape->GetDim(0) : -1);
        return ge::GRAPH_FAILED;
    }

    gert::Shape* yShape = context->GetOutputShape(IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    yShape->SetDimNum(MATMUL_FP32_MIN_DIM_NUM);
    yShape->SetDim(0, mDim);
    yShape->SetDim(1, nDim);
    OP_LOGD(context->GetNodeName(), "End to do InferShapeMatmulFp32, y=[%ld, %ld]", mDim, nDim);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMatmulFp32(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeMatmulFp32");
    context->SetOutputDataType(IDX_Y, ge::DT_FLOAT);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeMatmulFp32");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MatmulFp32).InferShape(InferShapeMatmulFp32).InferDataType(InferDataTypeMatmulFp32);
} // namespace ops
