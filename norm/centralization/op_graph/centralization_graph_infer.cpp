/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include "centralization_proto.h"
#include "error_util.h"
#include "exe_graph/runtime/shape.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"

namespace ge {
namespace {
constexpr char FULL_SHAPE_ATTR[] = "_ctz_full_shape";

std::string GetNodeName(const Operator& op)
{
    AscendString name;
    if (op.GetName(name) == GRAPH_SUCCESS && name.GetString() != nullptr) {
        return name.GetString();
    }
    return "Centralization";
}

bool ShapesCompatible(const std::vector<int64_t>& x, const std::vector<int64_t>& y)
{
    if (y.empty() || x == UNKNOWN_RANK || y == UNKNOWN_RANK) {
        return true;
    }
    return x.size() == y.size() && std::equal(x.begin(), x.end(), y.begin(), [](int64_t a, int64_t b) {
               return a == UNKNOWN_DIM || b == UNKNOWN_DIM || a == b;
           });
}

bool IsAscend950Target()
{
    fe::PlatformInfo platform{};
    fe::OptionalInfo options{};
    return fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform, options) == GRAPH_SUCCESS &&
           platform.str_info.short_soc_version == "Ascend950";
}

graphStatus RecordRuntimeShape(Operator& op, const std::vector<int64_t>& dims)
{
    if (!IsAscend950Target()) {
        return GRAPH_SUCCESS;
    }
    // Keep the complete shape if it exceeds the runtime capacity. Preserve the unknown-rank marker for tiling.
    const std::vector<int64_t> empty;
    const auto& expected = dims.size() > gert::Shape::kMaxDimNum || dims == UNKNOWN_RANK ? dims : empty;
    op.SetAttr(FULL_SHAPE_ATTR, expected);
    std::vector<int64_t> stored;
    if (op.GetAttr(FULL_SHAPE_ATTR, stored) != GRAPH_SUCCESS || stored != expected) {
        OP_LOGE(GetNodeName(op).c_str(), "Failed to record the Centralization input shape for tiling.");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

graphStatus CheckFormat(const std::string& node, const char* port, Format format)
{
    if (format != FORMAT_ND && format != FORMAT_RESERVED) {
        OP_LOGE_FOR_INVALID_FORMAT(node.c_str(), port, Ops::Base::ToString(format), "ND");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace

IMPLEMT_VERIFIER(Centralization, VerifyCentralization)
{
    const auto node = GetNodeName(op);
    const auto x = op.GetInputDescByName("x");
    const auto y = op.GetOutputDescByName("y");
    const auto xType = x.GetDataType();
    if (xType != DT_UNDEFINED && xType != DT_FLOAT && xType != DT_FLOAT16) {
        OP_LOGE_FOR_INVALID_DTYPE(node.c_str(), "x", Ops::Base::ToString(xType), "FLOAT or FLOAT16");
        return GRAPH_FAILED;
    }
    if (CheckFormat(node, "x", x.GetFormat()) != GRAPH_SUCCESS ||
        CheckFormat(node, "y", y.GetFormat()) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    const auto xShape = x.GetShape();
    const auto yShape = y.GetShape();
    const auto xDims = xShape.GetDims();
    if (!ShapesCompatible(xDims, yShape.GetDims())) {
        OP_LOGE_FOR_INVALID_SHAPE(node.c_str(), "y", Shape2String(yShape), Shape2String(xShape));
        return GRAPH_FAILED;
    }
    return RecordRuntimeShape(op, xDims);
}
VERIFY_FUNC_REG(Centralization, VerifyCentralization);

IMPLEMT_COMMON_INFERFUNC(CentralizationInferShape)
{
    const auto input = op.GetInputDescByName("x");
    const auto shape = input.GetShape();
    const auto dims = shape.GetDims();
    if (dims.empty()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(GetNodeName(op).c_str(), "x rank", "0", "rank must be positive");
        return GRAPH_FAILED;
    }
    auto output = op.GetOutputDescByName("y");
    output.SetShape(shape);
    output.SetOriginShape(input.GetOriginShape());
    output.SetDataType(input.GetDataType());
    std::vector<std::pair<int64_t, int64_t>> range;
    if (input.GetShapeRange(range) == GRAPH_SUCCESS && output.SetShapeRange(range) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (op.UpdateOutputDesc("y", output) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return RecordRuntimeShape(op, dims);
}
COMMON_INFER_FUNC_REG(Centralization, CentralizationInferShape);
} // namespace ge

namespace ops {

static ge::graphStatus InferDataTypeForCentralization(gert::InferDataTypeContext* context)
{
    const ge::DataType xDtype = context->GetInputDataType(0);
    return context->SetOutputDataType(0, xDtype);
}

IMPL_OP(Centralization).InferDataType(InferDataTypeForCentralization);

} // namespace ops
