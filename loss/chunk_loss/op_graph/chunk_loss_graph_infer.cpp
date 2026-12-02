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
 * \file chunk_loss_graph_infer.cpp
 * \brief ChunkLoss InferDataType (graph infer)
 *
 * loss/max/sum are float32; dH matches hidden dtype.
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
ge::graphStatus InferDataTypeChunkLoss(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeChunkLoss");
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    context->SetOutputDataType(3, context->GetInputDataType(0));
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeChunkLoss");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ChunkLoss).InferDataType(InferDataTypeChunkLoss);
} // namespace ops
