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
 * \file test_geir_embedding.cpp
 * \brief Embedding GE IR example: build the Embedding graph (lookup weight by indices),
 *        run it on device 0, and compare the result with the host-side reference.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "securec.h"

#include "graph.h"
#include "graph/operator.h"
#include "graph/operator_reg.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "ge_ir_build.h"

#include "../op_graph/embedding_proto.h"

#define GEIR_FAILED -1
#define GEIR_SUCCESS 0

constexpr size_t TIME_BUFFER_SIZE = 64;
constexpr const char* const GE_EXEC_DEVICE_ID_KEY = "ge.exec.deviceId";
constexpr const char* const GE_EXEC_DEVICE_ID_VALUE = "0";
constexpr const char* const GE_GRAPH_RUN_MODE_KEY = "ge.graphRunMode";
constexpr const char* const GE_GRAPH_RUN_MODE_VALUE = "1";
constexpr const char* const GRAPH_DUMP_PATH = "./dump";

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge

using namespace ge;
using std::map;
using std::string;
using std::vector;

namespace {
const vector<int64_t> WEIGHT_SHAPE = {4, 3};
const vector<int64_t> INDICES_SHAPE = {2, 2};
const vector<int64_t> Y_SHAPE = {2, 2, 3};
const DataType WEIGHT_DTYPE = DT_FLOAT;
const DataType INDICES_DTYPE = DT_INT64;
const vector<float> WEIGHT_DATA = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
const vector<int64_t> INDICES_DATA = {0, 3, 2, 1};
constexpr float TOLERANCE = 1e-5f;

string GetTime()
{
    const time_t currentTime = time(nullptr);
    const std::tm* localTime = localtime(&currentTime);
    if (localTime == nullptr) {
        return string();
    }
    char timeBuffer[TIME_BUFFER_SIZE] = {0};
    if (strftime(timeBuffer, sizeof(timeBuffer), "%Y-%m-%d %H:%M:%S,000", localTime) == 0) {
        return string();
    }
    return timeBuffer;
}

template <typename T>
int32_t GenerateTensorData(const vector<int64_t>& shapes, Tensor& inputTensor, TensorDesc& inputTensorDesc,
                           const vector<T>& values, vector<uint8_t*>& hostBuffers)
{
    inputTensorDesc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (auto dim : shapes) {
        size *= dim;
    }
    if (size != values.size()) {
        printf("%s - ERROR - [XIR]: Input data size %zu does not match shape size %zu\n", GetTime().c_str(),
               values.size(), size);
        return GEIR_FAILED;
    }
    const size_t bytes = size * sizeof(T);
    auto* data = new (std::nothrow) uint8_t[bytes];
    if (data == nullptr) {
        printf("%s - ERROR - [XIR]: Allocate host buffer failed, required bytes=%zu\n", GetTime().c_str(), bytes);
        return GEIR_FAILED;
    }
    if (memcpy_s(data, bytes, values.data(), bytes) != EOK) {
        printf("%s - ERROR - [XIR]: Copy input data to host buffer failed, bytes=%zu\n", GetTime().c_str(), bytes);
        delete[] data;
        return GEIR_FAILED;
    }
    inputTensor = Tensor(inputTensorDesc, data, bytes);
    hostBuffers.push_back(data);
    return GEIR_SUCCESS;
}

void FreeHostBuffers(vector<uint8_t*>& hostBuffers)
{
    for (auto* buffer : hostBuffers) {
        delete[] buffer;
    }
    hostBuffers.clear();
}

template <typename T>
int32_t AddInput(int32_t index, DataType dtype, const vector<int64_t>& shape, const vector<T>& data,
                 const std::function<void(Operator&)>& setInput, Graph& graph, vector<Tensor>& inputTensors,
                 vector<Operator>& inputOps, vector<uint8_t*>& hostBuffers)
{
    const string placeholderName = "placeholder" + std::to_string(index);
    auto placeholder = op::Data(placeholderName.c_str()).set_attr_index(index - 1);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    Tensor tensor;
    int32_t ret = GenerateTensorData(shape, tensor, desc, data, hostBuffers);
    if (ret != GEIR_SUCCESS) {
        return GEIR_FAILED;
    }
    placeholder.update_input_desc_x(desc);
    placeholder.update_output_desc_y(desc);
    inputTensors.push_back(tensor);
    const Status status = graph.AddOp(placeholder);
    if (status != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add op %s to graph failed, ret=%d\n", GetTime().c_str(), placeholderName.c_str(),
               static_cast<int32_t>(status));
        return GEIR_FAILED;
    }
    setInput(placeholder);
    inputOps.push_back(placeholder);
    return GEIR_SUCCESS;
}

vector<float> ComputeReference()
{
    const int64_t cols = WEIGHT_SHAPE[1];
    vector<float> expected;
    expected.reserve(INDICES_DATA.size() * cols);
    for (auto idx : INDICES_DATA) {
        for (int64_t col = 0; col < cols; ++col) {
            expected.push_back(WEIGHT_DATA[idx * cols + col]);
        }
    }
    return expected;
}

int32_t CheckOutput(const vector<ge::Tensor>& output)
{
    if (output.size() != 1) {
        printf("%s - ERROR - [XIR]: Unexpected output count %zu\n", GetTime().c_str(), output.size());
        return GEIR_FAILED;
    }
    const TensorDesc& desc = output[0].GetTensorDesc();
    if (desc.GetDataType() != WEIGHT_DTYPE || desc.GetShape().GetDims() != Y_SHAPE) {
        printf("%s - ERROR - [XIR]: Unexpected output desc, actual dtype=%d, expected dtype=%d\n", GetTime().c_str(),
               static_cast<int32_t>(desc.GetDataType()), static_cast<int32_t>(WEIGHT_DTYPE));
        return GEIR_FAILED;
    }
    const auto* result = static_cast<const float*>(static_cast<const void*>(output[0].GetData()));
    if (result == nullptr) {
        printf("%s - ERROR - [XIR]: Output data is nullptr\n", GetTime().c_str());
        return GEIR_FAILED;
    }
    const vector<float> expected = ComputeReference();
    for (size_t i = 0; i < expected.size(); ++i) {
        printf("result[%zu] is: %f, expected: %f\n", i, result[i], expected[i]);
        if (std::fabs(result[i] - expected[i]) > TOLERANCE) {
            printf("%s - ERROR - [XIR]: Precision check failed\n", GetTime().c_str());
            return GEIR_FAILED;
        }
    }
    printf("%s - INFO - [XIR]: Precision check passed\n", GetTime().c_str());
    return GEIR_SUCCESS;
}

void PrintGeErrorMsg()
{
    const ge::AscendString errorMsg = ge::GEGetErrorMsgV2();
    const char* msg = errorMsg.GetString();
    printf("Error message: %s\n", (msg != nullptr) ? msg : "");
}
} // namespace

int32_t CreateOpInGraph(std::vector<ge::Tensor>& inputTensors, std::vector<Operator>& inputOps,
                        std::vector<Operator>& outputs, Graph& graph, vector<uint8_t*>& hostBuffers)
{
    // Build the Embedding operator: no attribute, inputs are x (embedding matrix) and indices, output is y.
    auto embedding = op::Embedding("embedding");
    int32_t ret = AddInput(
        1, WEIGHT_DTYPE, WEIGHT_SHAPE, WEIGHT_DATA, [&embedding](Operator& op) { embedding.set_input_x(op); }, graph,
        inputTensors, inputOps, hostBuffers);
    if (ret != GEIR_SUCCESS) {
        return GEIR_FAILED;
    }
    ret = AddInput(
        2, INDICES_DTYPE, INDICES_SHAPE, INDICES_DATA, [&embedding](Operator& op) { embedding.set_input_indices(op); },
        graph, inputTensors, inputOps, hostBuffers);
    if (ret != GEIR_SUCCESS) {
        return GEIR_FAILED;
    }
    embedding.update_output_desc_y(TensorDesc(ge::Shape(Y_SHAPE), FORMAT_ND, WEIGHT_DTYPE));
    outputs.push_back(embedding);
    return GEIR_SUCCESS;
}

int main()
{
    const char* graphName = "tc_ge_irrun_test_embedding";
    Graph graph(graphName);
    std::vector<ge::Tensor> inputTensors;
    vector<uint8_t*> hostBuffers;
    std::vector<Operator> inputOps{};
    std::vector<Operator> outputs{};

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> globalOptions = {{GE_EXEC_DEVICE_ID_KEY, GE_EXEC_DEVICE_ID_VALUE},
                                                          {GE_GRAPH_RUN_MODE_KEY, GE_GRAPH_RUN_MODE_VALUE}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != GEIR_SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge using ge global options failed, ret=%d\n", GetTime().c_str(),
               static_cast<int32_t>(ret));
        return GEIR_FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());

    ret = CreateOpInGraph(inputTensors, inputOps, outputs, graph, hostBuffers);
    if (ret != GEIR_SUCCESS) {
        printf("%s - ERROR - [XIR]: Create compute graph failed\n", GetTime().c_str());
        FreeHostBuffers(hostBuffers);
        ge::GEFinalize();
        return GEIR_FAILED;
    }

    if (!inputOps.empty() && !outputs.empty()) {
        graph.SetInputs(inputOps).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> buildOptions = {};
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        FreeHostBuffers(hostBuffers);
        ge::GEFinalize();
        return GEIR_FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graphOptions = {};
    uint32_t graphId = 0;
    ret = session->AddGraph(graphId, graph, graphOptions);
    if (ret != GEIR_SUCCESS) {
        PrintGeErrorMsg();
        printf("%s - ERROR - [XIR]: Add graph failed, ret=%d\n", GetTime().c_str(), static_cast<int32_t>(ret));
        delete session;
        inputTensors.clear();
        FreeHostBuffers(hostBuffers);
        ge::GEFinalize();
        return GEIR_FAILED;
    }
    printf("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string filePath = GRAPH_DUMP_PATH;
    aclgrphDumpGraph(graph, filePath.c_str(), filePath.length());

    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> outputTensors;
    ret = session->RunGraph(graphId, inputTensors, outputTensors);
    if (ret != GEIR_SUCCESS) {
        PrintGeErrorMsg();
        printf("%s - ERROR - [XIR]: Run graph failed, ret=%d\n", GetTime().c_str(), static_cast<int32_t>(ret));
        delete session;
        inputTensors.clear();
        outputTensors.clear();
        FreeHostBuffers(hostBuffers);
        ge::GEFinalize();
        return GEIR_FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    // Compare with the host-side reference result (lookup weight by indices).
    const int32_t checkRet = CheckOutput(outputTensors);

    // Release the session and tensors first, then the host-side input buffers, and call GEFinalize at last.
    delete session;
    inputTensors.clear();
    outputTensors.clear();
    FreeHostBuffers(hostBuffers);

    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != GEIR_SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize ir graph session failed, ret=%d\n", GetTime().c_str(),
               static_cast<int32_t>(ret));
        return GEIR_FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return (checkRet == GEIR_SUCCESS) ? GEIR_SUCCESS : GEIR_FAILED;
}
