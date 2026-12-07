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
 * \file test_geir_adam_apply_one_with_decay_assign.cpp
 * \brief GEIR invocation example for AdamApplyOneWithDecayAssign.
 */

#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <vector>
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"
#include "../op_graph/adam_apply_one_with_decay_assign_proto.h"

#define FAILED -1
#define SUCCESS 0
#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define ADD_INPUT(inputIndex, inputName, inputDtype, inputShape, inputValue)                                         \
    vector<int64_t> placeholder##inputIndex##_shape = inputShape;                                                    \
    auto placeholder##inputIndex = op::Data(("placeholder" + std::to_string(inputIndex)).c_str()).set_attr_index(0); \
    TensorDesc placeholder##inputIndex##_desc = TensorDesc(ge::Shape(placeholder##inputIndex##_shape), FORMAT_ND,    \
                                                           inputDtype);                                              \
    placeholder##inputIndex##_desc.SetPlacement(ge::kPlacementHost);                                                 \
    Tensor tensor_placeholder##inputIndex;                                                                           \
    ret = GenOnesDataFloat32(placeholder##inputIndex##_shape, tensor_placeholder##inputIndex,                        \
                             placeholder##inputIndex##_desc, inputValue, inputBuffers);                              \
    if (ret != SUCCESS) {                                                                                            \
        LOG_PRINT("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                            \
        return FAILED;                                                                                               \
    }                                                                                                                \
    placeholder##inputIndex.update_input_desc_x(placeholder##inputIndex##_desc);                                     \
    placeholder##inputIndex.update_output_desc_y(placeholder##inputIndex##_desc);                                    \
    input.push_back(tensor_placeholder##inputIndex);                                                                 \
    graph.AddOp(placeholder##inputIndex);                                                                            \
    adamApplyOneWithDecayAssign1.set_input_##inputName(placeholder##inputIndex);                                     \
    inputs.push_back(placeholder##inputIndex)

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_FLOAT) {
        return 4;
    }
    if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16 || dt == ge::DT_INT16 || dt == ge::DT_UINT16) {
        return 2;
    }
    if (dt == ge::DT_INT32 || dt == ge::DT_UINT32) {
        return 4;
    }
    if (dt == ge::DT_INT64 || dt == ge::DT_UINT64) {
        return 8;
    }
    return 1;
}

int32_t GenOnesDataFloat32(const vector<int64_t>& shapes, Tensor& inputTensor, TensorDesc& inputTensorDesc, float value,
                           vector<std::unique_ptr<float[]>>& buffers)
{
    inputTensorDesc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (int64_t dim : shapes) {
        if (dim < 0) {
            return FAILED;
        }
        size *= static_cast<size_t>(dim);
    }
    std::unique_ptr<float[]> data(new (std::nothrow) float[size]);
    if (data == nullptr) {
        return FAILED;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = value;
    }
    const uint32_t dataLen = size * sizeof(float);
    inputTensor = Tensor(inputTensorDesc, reinterpret_cast<uint8_t*>(data.get()), dataLen);
    buffers.push_back(std::move(data));
    return SUCCESS;
}

int32_t WriteDataToFile(const string& binFile, uint64_t dataSize, const uint8_t* inputData)
{
    if (dataSize > 0 && inputData == nullptr) {
        return FAILED;
    }
    FILE* fp = fopen(binFile.c_str(), "wb");
    if (fp == nullptr) {
        LOG_PRINT("Failed to open %s for writing\n", binFile.c_str());
        return FAILED;
    }
    const size_t written = fwrite(inputData, sizeof(uint8_t), dataSize, fp);
    const int closeRet = fclose(fp);
    if (written != dataSize || closeRet != 0) {
        LOG_PRINT("Failed to write %s\n", binFile.c_str());
        return FAILED;
    }
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, vector<ge::Tensor>& input, vector<Operator>& inputs, vector<Operator>& outputs,
                     Graph& graph, vector<std::unique_ptr<float[]>>& inputBuffers)
{
    Status ret = SUCCESS;
    auto adamApplyOneWithDecayAssign1 = op::AdamApplyOneWithDecayAssign("adamApplyOneWithDecayAssign1");
    vector<int64_t> xShape = {640};
    ADD_INPUT(1, input0, inDtype, xShape, 0.1F);
    ADD_INPUT(2, input1, inDtype, xShape, 0.2F);
    ADD_INPUT(3, input2, inDtype, xShape, 0.1F);
    ADD_INPUT(4, input3, inDtype, xShape, 1.0F);
    ADD_INPUT(5, input4, inDtype, {}, 0.001F);
    ADD_INPUT(6, mul0_x, inDtype, {}, 0.9F);
    ADD_INPUT(7, mul1_x, inDtype, {}, 0.1F);
    ADD_INPUT(8, mul2_x, inDtype, {}, 0.99F);
    ADD_INPUT(9, mul3_x, inDtype, {}, 0.01F);
    ADD_INPUT(10, mul4_x, inDtype, {}, 0.01F);
    ADD_INPUT(11, add2_y, inDtype, {}, 0.00000001F);
    outputs.push_back(adamApplyOneWithDecayAssign1);
    return SUCCESS;
}

int main()
{
    const char* graphName = "tc_ge_irrun_test";
    Graph graph(graphName);
    vector<ge::Tensor> input;
    vector<Operator> inputs;
    vector<Operator> outputs;
    vector<std::unique_ptr<float[]>> inputBuffers;

    LOG_PRINT("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }

    const DataType inDtype = DT_FLOAT;
    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph, inputBuffers);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }
    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    map<AscendString, AscendString> buildOptions;
    std::unique_ptr<ge::Session> session(new (std::nothrow) ge::Session(buildOptions));
    if (session == nullptr) {
        LOG_PRINT("%s - ERROR - [XIR]: Create ir session failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }

    map<AscendString, AscendString> graphOptions;
    uint32_t graphId = 0;
    ret = session->AddGraph(graphId, graph, graphOptions);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Add graph to ir session failed\n", GetTime().c_str());
        session.reset();
        ge::GEFinalize();
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Session add ir compute graph success\n", GetTime().c_str());

    const string filePath = "./dump";
    ret = aclgrphDumpGraph(graph, filePath.c_str(), filePath.length());
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Dump graph failed\n", GetTime().c_str());
        session.reset();
        ge::GEFinalize();
        return FAILED;
    }

    vector<ge::Tensor> output;
    ret = session->RunGraph(graphId, input, output);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        session.reset();
        ge::GEFinalize();
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    for (size_t i = 0; i < input.size(); ++i) {
        const string inputFile = "./tc_ge_irrun_test_0008_npu_input_" + std::to_string(i) + ".bin";
        const uint8_t* inputData = input[i].GetData();
        const int64_t inputShape = input[i].GetTensorDesc().GetShape().GetShapeSize();
        const uint32_t dataSize = inputShape * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile(inputFile, dataSize, inputData) != SUCCESS) {
            session.reset();
            ge::GEFinalize();
            return FAILED;
        }
    }

    for (size_t i = 0; i < output.size(); ++i) {
        const string outputFile = "./tc_ge_irrun_test_0008_npu_output_" + std::to_string(i) + ".bin";
        const uint8_t* outputData = output[i].GetData();
        const int64_t outputShape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        const uint32_t dataSize = outputShape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile(outputFile, dataSize, outputData) != SUCCESS) {
            session.reset();
            ge::GEFinalize();
            return FAILED;
        }
        const float* resultData = reinterpret_cast<const float*>(outputData);
        for (int64_t j = 0; j < outputShape; ++j) {
            LOG_PRINT("result[%lld] is: %f\n", static_cast<long long>(j), resultData[j]);
        }
    }

    ge::AscendString errorMsg = ge::GEGetErrorMsgV2();
    const char* errorStr = errorMsg.GetString();
    LOG_PRINT("Error message: %s\n", errorStr == nullptr ? "" : errorStr);
    ge::AscendString warningMsg = ge::GEGetWarningMsgV2();
    const char* warningStr = warningMsg.GetString();
    LOG_PRINT("Warning message: %s\n", warningStr == nullptr ? "" : warningStr);

    session.reset();
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
