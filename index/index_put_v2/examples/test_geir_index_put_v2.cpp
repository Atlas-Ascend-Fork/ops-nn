/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// IndexPutV2 GEIR example for Ascend950PR/Ascend950DT.
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "graph/error_codes.h"
#include "securec.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/index_put_v2_proto.h"

// Keep the Data and Const declarations local to avoid pulling unrelated operator domains into this example.
#ifndef OPS_PROTO_DEF_DATA
#define OPS_PROTO_DEF_DATA
namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge
#endif // OPS_PROTO_DEF_DATA

#ifndef OPS_PROTO_DEF_CONST
#define OPS_PROTO_DEF_CONST
namespace ge {
REG_OP(Const).OUTPUT(y, TensorType::ALL()).ATTR(value, Tensor, Tensor()).OP_END_FACTORY_REG(Const)
} // namespace ge
#endif // OPS_PROTO_DEF_CONST

namespace {
constexpr int FAILED = -1;
constexpr int SUCCESS = 0;
constexpr int64_t ROW_COUNT = 2;
constexpr int64_t COLUMN_COUNT = 256;
constexpr float REPLACEMENT_VALUE = 5.0F;
constexpr int64_t METADATA_ELEMENT_COUNT = 2;
constexpr int32_t INDICES_DATA_INDEX = 2;
constexpr char geExecDeviceIdKey[] = "ge.exec.deviceId";
constexpr char geDeviceIdValue[] = "0";
constexpr char geGraphRunModeKey[] = "ge.graphRunMode";
constexpr char geGraphRunModeValue[] = "1";
constexpr char indexPutNodeName[] = "index_put_v2";
constexpr char accumulateAttrKey[] = "accumulate";
constexpr char constValueAttrKey[] = "value";
constexpr char xDataNodeName[] = "x";
constexpr char valueDataNodeName[] = "value";
constexpr char indicesDataNodeName[] = "indices";
constexpr char indexedSizesNodeName[] = "indexed_sizes";
constexpr char indexedStridesNodeName[] = "indexed_strides";
constexpr char indexPutGraphName[] = "index_put_v2_graph";

void LogGeFailure(const char* operation, ge::Status status)
{
    std::fprintf(stderr, "%s failed, rc=%u.\n", operation, static_cast<unsigned int>(status));
    const ge::AscendString detail = ge::GEGetErrorMsgV2();
    const char* message = detail.GetString();
    if (message != nullptr && message[0] != '\0') {
        std::fprintf(stderr, "GE error detail: %s\n", message);
    } else {
        std::fprintf(stderr, "GE error detail is unavailable; check the device, CANN environment, and GE logs.\n");
    }
}

ge::Status FinalizeGe()
{
    const ge::Status status = ge::GEFinalize();
    if (status != ge::SUCCESS) {
        LogGeFailure("GEFinalize", status);
    }
    return status;
}

template <typename T>
ge::graphStatus BuildTensor(const std::vector<int64_t>& shape, ge::DataType dtype, const std::vector<T>& values,
                            ge::Tensor& tensor)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetRealDimCnt(shape.size());

    ge::graphStatus status = tensor.SetTensorDesc(desc);
    if (status != ge::GRAPH_SUCCESS) {
        LogGeFailure("Tensor::SetTensorDesc", status);
        return status;
    }
    const void* const valuesData = static_cast<const void*>(values.data());
    status = tensor.SetData(static_cast<const uint8_t*>(valuesData), values.size() * sizeof(T));
    if (status != ge::GRAPH_SUCCESS) {
        LogGeFailure("Tensor::SetData", status);
        return status;
    }
    return ge::GRAPH_SUCCESS;
}

ge::op::Data CreateDataOp(const char* name, int32_t index, const ge::Tensor& tensor, ge::graphStatus& status)
{
    auto data = ge::op::Data(name).set_attr_index(index);
    const ge::TensorDesc desc = tensor.GetTensorDesc();
    status = data.update_input_desc_x(desc);
    if (status != ge::GRAPH_SUCCESS) {
        std::fprintf(stderr, "Data input %s has an invalid descriptor.\n", name);
        LogGeFailure("Data::update_input_desc_x", status);
        return data;
    }
    status = data.update_output_desc_y(desc);
    if (status != ge::GRAPH_SUCCESS) {
        std::fprintf(stderr, "Data output %s has an invalid descriptor.\n", name);
        LogGeFailure("Data::update_output_desc_y", status);
        return data;
    }
    return data;
}

ge::op::Const CreateConstOp(const char* name, const ge::Tensor& tensor, ge::graphStatus& status)
{
    auto constant = ge::op::Const(name);
    constant.SetAttr(constValueAttrKey, tensor);
    status = constant.update_output_desc_y(tensor.GetTensorDesc());
    if (status != ge::GRAPH_SUCCESS) {
        std::fprintf(stderr, "Const output %s has an invalid descriptor.\n", name);
        LogGeFailure("Const::update_output_desc_y", status);
    }
    return constant;
}

ge::graphStatus CreateGraph(std::vector<ge::Tensor>& inputs, std::vector<ge::Operator>& graphInputs,
                            std::vector<ge::Operator>& graphOutputs, ge::Graph& graph)
{
    const std::vector<int64_t> xShape = {ROW_COUNT, COLUMN_COUNT};
    const std::vector<int64_t> valueShape = {1, COLUMN_COUNT};
    const std::vector<int64_t> metadataShape = {METADATA_ELEMENT_COUNT};
    const std::vector<int64_t> indicesShape = {1};
    ge::graphStatus status = ge::GRAPH_SUCCESS;

    // Input x has two rows. The second row is replaced by value through indices={1}.
    ge::Tensor xTensor;
    status = BuildTensor<float>(xShape, ge::DT_FLOAT, std::vector<float>(ROW_COUNT * COLUMN_COUNT, 0.0F), xTensor);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    ge::Tensor valueTensor;
    status = BuildTensor<float>(valueShape, ge::DT_FLOAT, std::vector<float>(COLUMN_COUNT, REPLACEMENT_VALUE),
                                valueTensor);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    ge::Tensor indicesTensor;
    status = BuildTensor<int64_t>(indicesShape, ge::DT_INT64, {1}, indicesTensor);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    // indexed_sizes={1, 0} marks axis 0 as indexed and axis 1 as a full slice.
    ge::Tensor indexedSizesTensor;
    status = BuildTensor<int64_t>(metadataShape, ge::DT_INT64, {1, 0}, indexedSizesTensor);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    ge::Tensor indexedStridesTensor;
    status = BuildTensor<int64_t>(metadataShape, ge::DT_INT64, {COLUMN_COUNT, 1}, indexedStridesTensor);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    auto x = CreateDataOp(xDataNodeName, 0, xTensor, status);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    auto value = CreateDataOp(valueDataNodeName, 1, valueTensor, status);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    auto indices = CreateDataOp(indicesDataNodeName, INDICES_DATA_INDEX, indicesTensor, status);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    auto indexedSizes = CreateConstOp(indexedSizesNodeName, indexedSizesTensor, status);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    auto indexedStrides = CreateConstOp(indexedStridesNodeName, indexedStridesTensor, status);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    status = graph.AddOp(x);
    if (status != ge::GRAPH_SUCCESS) {
        LogGeFailure("Graph::AddOp(x)", status);
        return status;
    }
    status = graph.AddOp(value);
    if (status != ge::GRAPH_SUCCESS) {
        LogGeFailure("Graph::AddOp(value)", status);
        return status;
    }
    status = graph.AddOp(indices);
    if (status != ge::GRAPH_SUCCESS) {
        LogGeFailure("Graph::AddOp(indices)", status);
        return status;
    }
    status = graph.AddOp(indexedSizes);
    if (status != ge::GRAPH_SUCCESS) {
        LogGeFailure("Graph::AddOp(indexed_sizes)", status);
        return status;
    }
    status = graph.AddOp(indexedStrides);
    if (status != ge::GRAPH_SUCCESS) {
        LogGeFailure("Graph::AddOp(indexed_strides)", status);
        return status;
    }

    auto indexPut = ge::op::IndexPutV2(indexPutNodeName);
    indexPut.set_input_x(x);
    indexPut.set_input_value(value);
    indexPut.set_input_indexed_sizes(indexedSizes);
    indexPut.set_input_indexed_strides(indexedStrides);
    indexPut.create_dynamic_input_indices(1).set_dynamic_input_indices(0, indices);
    indexPut.SetAttr(accumulateAttrKey, false);
    status = indexPut.update_output_desc_x(ge::TensorDesc(ge::Shape(xShape), ge::FORMAT_ND, ge::DT_FLOAT));
    if (status != ge::GRAPH_SUCCESS) {
        LogGeFailure("IndexPutV2::update_output_desc_x", status);
        return status;
    }

    inputs = {xTensor, valueTensor, indicesTensor};
    graphInputs = {x, value, indices};
    graphOutputs = {indexPut};
    return ge::GRAPH_SUCCESS;
}

bool CheckOutput(const std::vector<ge::Tensor>& outputs)
{
    constexpr size_t elementCount = ROW_COUNT * COLUMN_COUNT;
    constexpr size_t expectedByteSize = elementCount * sizeof(float);
    if (outputs.size() != 1) {
        std::fprintf(stderr, "Output count mismatch: actual=%zu, expected=1.\n", outputs.size());
        return false;
    }

    const ge::Tensor& output = outputs[0];
    const std::vector<int64_t> actualShape = output.GetTensorDesc().GetShape().GetDims();
    const std::vector<int64_t> expectedShape = {ROW_COUNT, COLUMN_COUNT};
    if (actualShape != expectedShape) {
        std::fprintf(stderr, "Output shape mismatch: actual rank=%zu, expected rank=%zu.\n", actualShape.size(),
                     expectedShape.size());
        std::fprintf(stderr, "Actual dims:");
        for (const int64_t dim : actualShape) {
            std::fprintf(stderr, " %ld", static_cast<long>(dim));
        }
        std::fprintf(stderr, "; expected dims: %ld %ld.\n", static_cast<long>(ROW_COUNT),
                     static_cast<long>(COLUMN_COUNT));
        return false;
    }

    const ge::DataType actualDtype = output.GetTensorDesc().GetDataType();
    if (actualDtype != ge::DT_FLOAT) {
        std::fprintf(stderr, "Output dtype mismatch: actual=%d, expected=%d (DT_FLOAT).\n",
                     static_cast<int>(actualDtype), static_cast<int>(ge::DT_FLOAT));
        return false;
    }
    if (output.GetSize() != expectedByteSize) {
        std::fprintf(stderr, "Output byte size mismatch: actual=%zu, expected=%zu.\n",
                     static_cast<size_t>(output.GetSize()), expectedByteSize);
        return false;
    }
    if (output.GetData() == nullptr) {
        std::fprintf(stderr, "Output buffer is null; expected a non-null buffer of %zu bytes.\n", expectedByteSize);
        return false;
    }

    for (size_t index = 0; index < elementCount; ++index) {
        float actual = 0.0F;
        const errno_t copyRet = memcpy_s(&actual, sizeof(actual), output.GetData() + (index * sizeof(float)),
                                         sizeof(actual));
        if (copyRet != EOK) {
            std::fprintf(stderr, "memcpy_s failed for output[%zu], rc=%d, destination=%zu bytes, source=%zu bytes.\n",
                         index, static_cast<int>(copyRet), sizeof(actual), sizeof(actual));
            return false;
        }
        const float expected = index < static_cast<size_t>(COLUMN_COUNT) ? 0.0F : REPLACEMENT_VALUE;
        if (actual != expected) {
            std::fprintf(stderr, "output[%zu]=%f, expected %f.\n", index, actual, expected);
            return false;
        }
    }
    return true;
}
} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> globalOptions = {
        {geExecDeviceIdKey, geDeviceIdValue},
        {geGraphRunModeKey, geGraphRunModeValue},
    };
    const ge::Status initStatus = ge::GEInitialize(globalOptions);
    if (initStatus != ge::SUCCESS) {
        LogGeFailure("GEInitialize", initStatus);
        return FAILED;
    }
    ge::Graph graph(indexPutGraphName);
    std::vector<ge::Tensor> inputs;
    std::vector<ge::Operator> graphInputs;
    std::vector<ge::Operator> graphOutputs;
    const ge::graphStatus createStatus = CreateGraph(inputs, graphInputs, graphOutputs, graph);
    if (createStatus != ge::GRAPH_SUCCESS) {
        LogGeFailure("CreateGraph", createStatus);
        static_cast<void>(FinalizeGe());
        return FAILED;
    }
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    int result = SUCCESS;
    {
        // AddGraph builds the graph in the session; RunGraph then executes it with the prepared input dataset.
        std::map<ge::AscendString, ge::AscendString> sessionOptions;
        ge::Session session(sessionOptions);
        const ge::Status addStatus = session.AddGraph(0, graph);
        if (addStatus != ge::SUCCESS) {
            LogGeFailure("AddGraph(graphId=0)", addStatus);
            result = FAILED;
        } else {
            std::vector<ge::Tensor> outputs;
            const ge::Status runStatus = session.RunGraph(0, inputs, outputs);
            if (runStatus != ge::SUCCESS) {
                LogGeFailure("RunGraph(graphId=0)", runStatus);
                result = FAILED;
            } else if (!CheckOutput(outputs)) {
                result = FAILED;
            }
        }
        // Release the session before finalizing GE resources.
    }

    if (FinalizeGe() != ge::SUCCESS) {
        result = FAILED;
    }
    if (result == SUCCESS) {
        std::printf("IndexPutV2 GEIR example PASSED.\n");
    }
    return result;
}
