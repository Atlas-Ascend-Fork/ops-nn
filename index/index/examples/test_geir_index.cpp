/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Index GEIR example for Ascend950PR/Ascend950DT.
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <system_error>
#include <vector>

#include "securec.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "graph/error_codes.h"
#include "graph.h"
#include "graph/operator_reg.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/index_proto.h"

// Keep the example independent of installed built-in prototype headers.
#ifndef OPS_PROTO_DEF_DATA
#define OPS_PROTO_DEF_DATA
namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge
#endif

#ifndef OPS_PROTO_DEF_CONST
#define OPS_PROTO_DEF_CONST
namespace ge {
REG_OP(Const).OUTPUT(y, TensorType::ALL()).ATTR(value, Tensor, Tensor()).OP_END_FACTORY_REG(Const)
} // namespace ge
#endif

namespace {
constexpr int64_t INPUT_ROW_COUNT = 2;
constexpr int64_t INPUT_COLUMN_COUNT = 3;
constexpr int64_t INDEX_COUNT = 2;
const std::vector<int64_t> X_SHAPE = {INPUT_ROW_COUNT, INPUT_COLUMN_COUNT};
const std::vector<int64_t> INDICES_SHAPE = {INDEX_COUNT};
const std::vector<int64_t> EXPECTED_OUTPUT_SHAPE = {INDEX_COUNT, INPUT_COLUMN_COUNT};
const std::vector<int64_t> INDEXED_STRIDES = {INPUT_COLUMN_COUNT, 1};

void LogGeFailure(const char* operation, const char* callee, ge::Status status)
{
    const ge::AscendString detail = ge::GEGetErrorMsgV2();
    const char* message = detail.GetString();
    if (message == nullptr || message[0] == '\0') {
        message = "unavailable";
    }
    std::fprintf(stderr, "%s failed: callee=%s, rc=%u, GE error=%s\n", operation, callee, static_cast<uint32_t>(status),
                 message);
}

bool CheckGraphStatus(ge::graphStatus status, const char* operation, const char* callee)
{
    if (status == ge::GRAPH_SUCCESS) {
        return true;
    }
    LogGeFailure(operation, callee, status);
    return false;
}

template <typename T>
bool SetTensorData(ge::Tensor& tensor, const ge::TensorDesc& desc, const std::vector<T>& values, const char* name)
{
    ge::graphStatus status = tensor.SetTensorDesc(desc);
    if (!CheckGraphStatus(status, "Tensor::SetTensorDesc", name)) {
        return false;
    }
    const auto size = values.size() * sizeof(T);
    const void* valuesAddr = static_cast<const void*>(values.data());
    status = tensor.SetData(static_cast<const uint8_t*>(valuesAddr), size);
    if (!CheckGraphStatus(status, "Tensor::SetData", name)) {
        return false;
    }
    return true;
}

ge::Operator MakeConst(const char* name, const std::vector<int64_t>& values)
{
    ge::TensorDesc desc(ge::Shape({static_cast<int64_t>(values.size())}), ge::FORMAT_ND, ge::DT_INT64);
    const void* valuesAddr = static_cast<const void*>(values.data());
    ge::Tensor tensor(desc, static_cast<const uint8_t*>(valuesAddr), values.size() * sizeof(int64_t));
    return ge::op::Const(name).set_attr_value(tensor);
}

bool CreateGraph(ge::Graph& graph, std::vector<ge::Tensor>& inputTensors, std::vector<ge::Operator>& inputs,
                 std::vector<ge::Operator>& outputs)
{
    // Input x contains two rows. Input indices selects row 1 and row 0; -2 is normalized to row 0.
    auto x = ge::op::Data("x").set_attr_index(0);
    ge::TensorDesc xDesc(ge::Shape(X_SHAPE), ge::FORMAT_ND, ge::DT_FLOAT);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetOriginFormat(ge::FORMAT_ND);
    xDesc.SetOriginShape(ge::Shape(X_SHAPE));
    ge::graphStatus status = x.update_input_desc_x(xDesc);
    if (!CheckGraphStatus(status, "Data::update_input_desc_x", "x")) {
        return false;
    }
    status = x.update_output_desc_y(xDesc);
    if (!CheckGraphStatus(status, "Data::update_output_desc_y", "x")) {
        return false;
    }
    ge::Tensor xTensor;
    if (!SetTensorData(xTensor, xDesc, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F}, "x")) {
        return false;
    }

    auto indices = ge::op::Data("indices").set_attr_index(1);
    ge::TensorDesc indicesDesc(ge::Shape(INDICES_SHAPE), ge::FORMAT_ND, ge::DT_INT64);
    indicesDesc.SetPlacement(ge::kPlacementHost);
    indicesDesc.SetOriginFormat(ge::FORMAT_ND);
    indicesDesc.SetOriginShape(ge::Shape(INDICES_SHAPE));
    status = indices.update_input_desc_x(indicesDesc);
    if (!CheckGraphStatus(status, "Data::update_input_desc_x", "indices")) {
        return false;
    }
    status = indices.update_output_desc_y(indicesDesc);
    if (!CheckGraphStatus(status, "Data::update_output_desc_y", "indices")) {
        return false;
    }
    ge::Tensor indicesTensor;
    if (!SetTensorData(indicesTensor, indicesDesc, std::vector<int64_t>{1, -2}, "indices")) {
        return false;
    }

    // indexed_sizes=[1,0] indexes dimension 0 and preserves dimension 1.
    auto indexedSizes = MakeConst("indexed_sizes", {1, 0});
    auto indexedStrides = MakeConst("indexed_strides", INDEXED_STRIDES);
    auto index = ge::op::Index("index");
    index.set_input_x(x);
    index.set_input_indexed_sizes(indexedSizes);
    index.set_input_indexed_strides(indexedStrides);
    index.create_dynamic_input_indices(1);
    index.set_dynamic_input_indices(0, indices);
    ge::TensorDesc yDesc(ge::Shape(EXPECTED_OUTPUT_SHAPE), ge::FORMAT_ND, ge::DT_FLOAT);
    yDesc.SetOriginFormat(ge::FORMAT_ND);
    yDesc.SetOriginShape(ge::Shape(EXPECTED_OUTPUT_SHAPE));
    status = index.update_output_desc_y(yDesc);
    if (!CheckGraphStatus(status, "Index::update_output_desc_y", "index")) {
        return false;
    }

    status = graph.AddOp(x);
    if (!CheckGraphStatus(status, "Graph::AddOp", "x")) {
        return false;
    }
    status = graph.AddOp(indices);
    if (!CheckGraphStatus(status, "Graph::AddOp", "indices")) {
        return false;
    }
    status = graph.AddOp(indexedSizes);
    if (!CheckGraphStatus(status, "Graph::AddOp", "indexed_sizes")) {
        return false;
    }
    status = graph.AddOp(indexedStrides);
    if (!CheckGraphStatus(status, "Graph::AddOp", "indexed_strides")) {
        return false;
    }
    status = graph.AddOp(index);
    if (!CheckGraphStatus(status, "Graph::AddOp", "index")) {
        return false;
    }
    inputTensors = {xTensor, indicesTensor};
    inputs = {x, indices};
    outputs = {index};
    return true;
}

bool CheckOutput(const std::vector<ge::Tensor>& outputs)
{
    const std::vector<float> expected = {4.0F, 5.0F, 6.0F, 1.0F, 2.0F, 3.0F};
    if (outputs.size() != 1 || outputs[0].GetTensorDesc().GetShape().GetDims() != EXPECTED_OUTPUT_SHAPE ||
        outputs[0].GetTensorDesc().GetDataType() != ge::DT_FLOAT ||
        outputs[0].GetSize() != expected.size() * sizeof(float) || outputs[0].GetData() == nullptr) {
        std::fprintf(stderr, "Unexpected output metadata or buffer\n");
        return false;
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        float value = 0.0F;
        if (memcpy_s(&value, sizeof(value), outputs[0].GetData() + i * sizeof(float), sizeof(value)) != EOK) {
            std::fprintf(stderr, "Failed to copy output[%zu] with memcpy_s\n", i);
            return false;
        }
        std::printf("output[%zu]=%.1f\n", i, static_cast<double>(value));
        if (value != expected[i]) {
            std::fprintf(stderr, "output[%zu] does not match the expected value %.1f\n", i,
                         static_cast<double>(expected[i]));
            return false;
        }
    }
    return true;
}

bool GetDeviceId(int argc, char* argv[], std::string& deviceId)
{
    deviceId = "0";
    if (argc <= 1) {
        return true;
    }
    const char* text = argv[1];
    if (text == nullptr || text[0] == '\0') {
        return false;
    }
    uint32_t value = 0;
    const char* const end = text + std::strlen(text);
    const auto result = std::from_chars(text, end, value, 10);
    if (result.ec != std::errc{} || result.ptr != end) {
        return false;
    }
    deviceId = text;
    return true;
}
} // namespace

int main(int argc, char* argv[])
{
    std::string deviceId;
    if (!GetDeviceId(argc, argv, deviceId)) {
        std::fprintf(stderr,
                     "Invalid device ID: expected a non-negative decimal uint32_t without trailing characters.\n");
        return 1;
    }
    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", deviceId.c_str()},
                                                                  {"ge.graphRunMode", "1"}};
    const ge::Status initStatus = ge::GEInitialize(globalOptions);
    if (initStatus != ge::SUCCESS) {
        LogGeFailure("GEInitialize", "ge::GEInitialize", initStatus);
        return 1;
    }

    int result = 0;
    ge::Graph graph("index_geir_950");
    std::vector<ge::Tensor> inputTensors;
    std::vector<ge::Operator> inputs;
    std::vector<ge::Operator> outputs;
    if (!CreateGraph(graph, inputTensors, inputs, outputs)) {
        std::fprintf(stderr, "CreateGraph failed; see the preceding operation diagnostics.\n");
        const ge::Status finalizeStatus = ge::GEFinalize();
        if (finalizeStatus != ge::SUCCESS) {
            LogGeFailure("GEFinalize", "ge::GEFinalize", finalizeStatus);
        }
        return 1;
    }
    graph.SetInputs(inputs).SetOutputs(outputs);

    {
        // AddGraph builds the graph, and RunGraph executes it with the prepared input dataset.
        std::map<ge::AscendString, ge::AscendString> sessionOptions;
        ge::Session session(sessionOptions);
        constexpr uint32_t graphId = 0;
        std::map<ge::AscendString, ge::AscendString> graphOptions;
        std::vector<ge::Tensor> outputTensors;
        const ge::Status addGraphStatus = session.AddGraph(graphId, graph, graphOptions);
        if (addGraphStatus != ge::SUCCESS) {
            LogGeFailure("AddGraph(graphId=0)", "ge::Session::AddGraph", addGraphStatus);
            result = 1;
        } else {
            const ge::Status runGraphStatus = session.RunGraph(graphId, inputTensors, outputTensors);
            if (runGraphStatus != ge::SUCCESS) {
                LogGeFailure("RunGraph(graphId=0)", "ge::Session::RunGraph", runGraphStatus);
                result = 1;
            } else if (!CheckOutput(outputTensors)) {
                result = 1;
            } else {
                std::printf("PASS: Index GEIR output matches the expected values\n");
            }
        }
    }

    // Release the GE environment after the Session has been destroyed.
    const ge::Status finalizeStatus = ge::GEFinalize();
    if (finalizeStatus != ge::SUCCESS) {
        LogGeFailure("GEFinalize", "ge::GEFinalize", finalizeStatus);
        return 1;
    }
    return result;
}
