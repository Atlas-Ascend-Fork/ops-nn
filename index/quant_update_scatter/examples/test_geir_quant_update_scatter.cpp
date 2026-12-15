/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_quant_update_scatter.cpp
 * \brief Graph-mode (GE IR) sample for the QuantUpdateScatter operator.
 */

#include <iostream>
#include <fstream>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/quant_update_scatter_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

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
    if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16) {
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

// Fill a host tensor with a float value (bytes are copied verbatim for the declared dtype).
int32_t GenFloatData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, float value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * sizeof(float);
    float* pData = new (std::nothrow) float[size];
    for (size_t i = 0; i < size; ++i) {
        pData[i] = value;
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

// Fill a host tensor with the given float values.
int32_t GenFloatVecData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                        const vector<float>& values)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * sizeof(float);
    float* pData = new (std::nothrow) float[size];
    for (size_t i = 0; i < size; ++i) {
        pData[i] = values[i];
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

// Fill an integer host tensor with a fixed value.
int32_t GenIntData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, int32_t value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * GetDataTypeSize(input_tensor_desc.GetDataType());
    int32_t* pData = new (std::nothrow) int32_t[size];
    for (size_t i = 0; i < size; ++i) {
        pData[i] = value;
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

// Fill an integer host tensor with the given values.
int32_t GenIntVecData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                      const vector<int32_t>& values)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * GetDataTypeSize(input_tensor_desc.GetDataType());
    int32_t* pData = new (std::nothrow) int32_t[size];
    for (size_t i = 0; i < size; ++i) {
        pData[i] = values[i];
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "w");
    fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    return SUCCESS;
}

int CreateOppInGraph(std::vector<ge::Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                     Graph& graph)
{
    Status ret = SUCCESS;
    auto quantUpdateScatter1 = op::QuantUpdateScatter("quantUpdateScatter1");

    std::vector<int64_t> varShape = {1, 1, 32};
    auto placeholder1 = op::Data("placeholder1").set_attr_index(0);
    TensorDesc placeholder1Desc = TensorDesc(ge::Shape(varShape), FORMAT_ND, DT_INT8);
    placeholder1Desc.SetPlacement(ge::kPlacementHost);
    placeholder1Desc.SetFormat(FORMAT_ND);
    Tensor tensorVar;
    ret = GenIntData(varShape, tensorVar, placeholder1Desc, 0);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return FAILED;
    }
    placeholder1.update_input_desc_x(placeholder1Desc);
    placeholder1.update_output_desc_y(placeholder1Desc);
    input.push_back(tensorVar);
    graph.AddOp(placeholder1);
    inputs.push_back(placeholder1);
    quantUpdateScatter1.set_input_var(placeholder1);

    std::vector<int64_t> indicesShape = {1};
    auto placeholder2 = op::Data("placeholder2").set_attr_index(1);
    TensorDesc placeholder2Desc = TensorDesc(ge::Shape(indicesShape), FORMAT_ND, DT_INT32);
    placeholder2Desc.SetPlacement(ge::kPlacementHost);
    placeholder2Desc.SetFormat(FORMAT_ND);
    Tensor tensorIndices;
    ret = GenIntData(indicesShape, tensorIndices, placeholder2Desc, 0);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return FAILED;
    }
    placeholder2.update_input_desc_x(placeholder2Desc);
    placeholder2.update_output_desc_y(placeholder2Desc);
    input.push_back(tensorIndices);
    graph.AddOp(placeholder2);
    inputs.push_back(placeholder2);
    quantUpdateScatter1.set_input_indices(placeholder2);

    std::vector<int64_t> updatesShape = {1, 1, 32};
    auto placeholder3 = op::Data("placeholder3").set_attr_index(2);
    TensorDesc placeholder3Desc = TensorDesc(ge::Shape(updatesShape), FORMAT_ND, DT_BF16);
    placeholder3Desc.SetPlacement(ge::kPlacementHost);
    placeholder3Desc.SetFormat(FORMAT_ND);
    Tensor tensorUpdates;
    ret = GenFloatData(updatesShape, tensorUpdates, placeholder3Desc, 1.0f);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return FAILED;
    }
    placeholder3.update_input_desc_x(placeholder3Desc);
    placeholder3.update_output_desc_y(placeholder3Desc);
    input.push_back(tensorUpdates);
    graph.AddOp(placeholder3);
    inputs.push_back(placeholder3);
    quantUpdateScatter1.set_input_updates(placeholder3);

    std::vector<int64_t> quant_scalesShape = {1, 1, 32};
    auto placeholder4 = op::Data("placeholder4").set_attr_index(3);
    TensorDesc placeholder4Desc = TensorDesc(ge::Shape(quant_scalesShape), FORMAT_ND, DT_BF16);
    placeholder4Desc.SetPlacement(ge::kPlacementHost);
    placeholder4Desc.SetFormat(FORMAT_ND);
    Tensor tensorQuant_scales;
    ret = GenFloatData(quant_scalesShape, tensorQuant_scales, placeholder4Desc, 0.5f);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return FAILED;
    }
    placeholder4.update_input_desc_x(placeholder4Desc);
    placeholder4.update_output_desc_y(placeholder4Desc);
    input.push_back(tensorQuant_scales);
    graph.AddOp(placeholder4);
    inputs.push_back(placeholder4);
    quantUpdateScatter1.set_input_quant_scales(placeholder4);

    quantUpdateScatter1.set_attr_reduce("update");
    quantUpdateScatter1.set_attr_axis(-2);
    quantUpdateScatter1.set_attr_quant_axis(-1);

    quantUpdateScatter1.update_output_desc_var(TensorDesc(ge::Shape({1, 1, 32}), FORMAT_ND, DT_INT8));

    outputs.push_back(quantUpdateScatter1);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_irrun_quant_update_scatter";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: AddGraph failed\n", GetTime().c_str());
        delete session;
        ge::GEFinalize();
        return FAILED;
    }

    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());
    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        std::cout << "output " << i << " dtype : " << output[i].GetTensorDesc().GetDataType() << std::endl;
        string output_file = "./tc_ge_irrun_quant_update_scatter_output_" + std::to_string(i) + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th output, shape size = " << output_shape << std::endl;
        uint32_t data_size = output_shape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        WriteDataToFile(output_file.c_str(), data_size, output_data_i);
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::cout << "Error message: " << error_msg.GetString() << std::endl;
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::cout << "Warning message: " << warning_msg.GetString() << std::endl;

    delete session;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: GEFinalize failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize success\n", GetTime().c_str());
    return SUCCESS;
}
