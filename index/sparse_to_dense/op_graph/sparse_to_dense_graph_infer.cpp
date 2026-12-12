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
 * \file sparse_to_dense_graph_infer.cpp
 * \brief
 */

#include <vector>

#include "error_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t kInputIndex2 = 2U;
constexpr size_t kOutputIndex0 = 0U;

static void ReportInferenceFailure(const char* opName, const std::string& reason)
{
    const std::string opNameStr(opName == nullptr ? "nil" : opName);
    const std::string msg = "Failed to execute operator " + opNameStr + ". Reason: " + reason + ".";
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opNameStr.c_str(), reason.c_str()};
    OP_LOGE_WITHOUT_REPORT(opNameStr.c_str(), "%s", msg.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1014", msgKey, msgValue);
}
} // namespace

static ge::graphStatus InferDtypeForSparseToDense(gert::InferDataTypeContext* context)
{
    OP_LOGI(context->GetNodeName(), "***runtime2.0 inferDtype***");
    OP_LOGI(context->GetNodeName(), "Begin to do InferDtypeForSparseToDense");
    DataType valuesType = context->GetInputDataType(kInputIndex2);
    OP_CHECK_IF(context->SetOutputDataType(kOutputIndex0, valuesType) != ge::GRAPH_SUCCESS,
                ReportInferenceFailure(context->GetNodeName(), "SparseToDense failed to set output y data type"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(SparseToDense).InferDataType(InferDtypeForSparseToDense);
} // namespace ops
