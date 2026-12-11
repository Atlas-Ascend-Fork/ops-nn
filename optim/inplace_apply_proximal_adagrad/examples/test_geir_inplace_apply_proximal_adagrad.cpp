/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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

#include "../op_graph/inplace_apply_proximal_adagrad_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define ADD_INPUT(intputIndex, intputName, intputDtype, inputShape)                                                 \
    vector<int64_t> placeholder##intputIndex##_shape = inputShape;                                                  \
    auto placeholder##intputIndex = op::Data("placeholder" + intputIndex).set_attr_index(0);                        \
    TensorDesc placeholder##intputIndex##_desc = TensorDesc(ge::Shape(placeholder##intputIndex##_shape), FORMAT_ND, \
                                                            intputDtype);                                           \
    placeholder##intputIndex##_desc.SetPlacement(ge::kPlacementHost);                                               \
    placeholder##intputIndex##_desc.SetFormat(FORMAT_ND);                                                           \
    Tensor tensor_placeholder##intputIndex;                                                                         \
    ret = GenOnesData(placeholder##intputIndex##_shape, tensor_placeholder##intputIndex,                            \
                      placeholder##intputIndex##_desc, intputDtype, 2);                                             \
    if (ret != SUCCESS) {                                                                                           \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                              \
        return FAILED;                                                                                              \
    }                                                                                                               \
    placeholder##intputIndex.update_input_desc_x(placeholder##intputIndex##_desc);                                  \
    input.push_back(tensor_placeholder##intputIndex);                                                               \
    graph.AddOp(placeholder##intputIndex);                                                                          \
    op1.set_input_##intputName(placeholder##intputIndex);                                                           \
    inputs.push_back(placeholder##intputIndex);

#define ADD_CONST_INPUT(intputIndex, intputName, intputDtype, inputShape, inputValue)                               \
    vector<int64_t> placeholder##intputIndex##_shape = inputShape;                                                  \
    auto placeholder##intputIndex = op::Const("placeholder" + intputIndex);                                         \
    TensorDesc placeholder##intputIndex##_desc = TensorDesc(ge::Shape(placeholder##intputIndex##_shape), FORMAT_ND, \
                                                            intputDtype);                                           \
    placeholder##intputIndex##_desc.SetPlacement(ge::kPlacementHost);                                               \
    placeholder##intputIndex##_desc.SetFormat(FORMAT_ND);                                                           \
    Tensor tensor_placeholder##intputIndex;                                                                         \
    ret = GenScalarData(tensor_placeholder##intputIndex, placeholder##intputIndex##_desc, intputDtype, inputValue); \
    if (ret != SUCCESS) {                                                                                           \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                              \
        return FAILED;                                                                                              \
    }                                                                                                               \
    placeholder##intputIndex.SetAttr("value", tensor_placeholder##intputIndex);                                     \
    placeholder##intputIndex.update_output_desc_y(placeholder##intputIndex##_desc);                                 \
    graph.AddOp(placeholder##intputIndex);                                                                          \
    op1.set_input_##intputName(placeholder##intputIndex);                                                           \
    op1.update_input_desc_##intputName(placeholder##intputIndex##_desc);                                            \
    inputs.push_back(placeholder##intputIndex);

#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape)                                       \
    TensorDesc outputName##outputIndex##_desc = TensorDesc(ge::Shape(outputShape), FORMAT_ND, outputDtype); \
    op1.update_output_desc_##outputName(outputName##outputIndex##_desc);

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
    uint32_t oneByte = 1;
    uint32_t twoByte = 2;
    uint32_t fourByte = 4;
    uint32_t eightByte = 8;

    if (dt == ge::DT_FLOAT) {
        return fourByte;
    } else if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16 || dt == ge::DT_INT16 || dt == ge::DT_UINT16) {
        return twoByte;
    } else if (dt == ge::DT_INT32 || dt == ge::DT_UINT32) {
        return fourByte;
    } else if (dt == ge::DT_INT64 || dt == ge::DT_UINT64) {
        return eightByte;
    } else if (dt == ge::DT_INT8) {
        return oneByte;
    }
    return oneByte;
}

uint16_t ConvertFloatToHalf(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFF;
    if (exponent <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exponent >= 0x1F) {
        return static_cast<uint16_t>(sign | 0x7C00);
    }
    uint32_t rounding_bias = 0xFFFU + ((mantissa >> 13) & 1U); // round to nearest even
    uint32_t rounded_mantissa = mantissa + rounding_bias;      // a carry out of bit 23 adds 1 to the exponent
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exponent) << 10) + (rounded_mantissa >> 13)));
}

uint16_t ConvertFloatToBf16(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    uint32_t roundingBias = 0x7FFFU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>((bits + roundingBias) >> 16);
}

int32_t GenOnesData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, DataType data_type,
                    int value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= static_cast<size_t>(shapes[i]);
    }
    if (data_type != ge::DT_FLOAT && data_type != ge::DT_FLOAT16 && data_type != ge::DT_BF16) {
        printf("%s - ERROR - [XIR]: Unsupported input data type\n", GetTime().c_str());
        return FAILED;
    }
    uint32_t dtypeSize = GetDataTypeSize(data_type);
    size_t data_len = size * dtypeSize;
    uint8_t* pData = new (std::nothrow) uint8_t[data_len];
    if (pData == nullptr) {
        printf("%s - ERROR - [XIR]: Allocate input data buffer failed\n", GetTime().c_str());
        return FAILED;
    }
    float valueF = static_cast<float>(value);
    for (size_t i = 0; i < size; ++i) {
        if (data_type == ge::DT_FLOAT) {
            memcpy(pData + i * dtypeSize, &valueF, sizeof(valueF));
        } else if (data_type == ge::DT_FLOAT16) {
            uint16_t halfValue = ConvertFloatToHalf(valueF);
            memcpy(pData + i * dtypeSize, &halfValue, sizeof(halfValue));
        } else {
            uint16_t bf16Value = ConvertFloatToBf16(valueF);
            memcpy(pData + i * dtypeSize, &bf16Value, sizeof(bf16Value));
        }
    }
    input_tensor = Tensor(input_tensor_desc, pData, data_len);
    delete[] pData;
    return SUCCESS;
}

int32_t GenScalarData(Tensor& input_tensor, TensorDesc& input_tensor_desc, DataType data_type, float value)
{
    input_tensor_desc.SetRealDimCnt(1);
    if (data_type != ge::DT_FLOAT && data_type != ge::DT_FLOAT16 && data_type != ge::DT_BF16) {
        printf("%s - ERROR - [XIR]: Unsupported input data type\n", GetTime().c_str());
        return FAILED;
    }
    uint32_t dtypeSize = GetDataTypeSize(data_type);
    uint8_t* pData = new (std::nothrow) uint8_t[dtypeSize];
    if (pData == nullptr) {
        printf("%s - ERROR - [XIR]: Allocate input data buffer failed\n", GetTime().c_str());
        return FAILED;
    }
    if (data_type == ge::DT_FLOAT) {
        memcpy(pData, &value, sizeof(value));
    } else if (data_type == ge::DT_FLOAT16) {
        uint16_t halfValue = ConvertFloatToHalf(value);
        memcpy(pData, &halfValue, sizeof(halfValue));
    } else {
        uint16_t bf16Value = ConvertFloatToBf16(value);
        memcpy(pData, &bf16Value, sizeof(bf16Value));
    }
    input_tensor = Tensor(input_tensor_desc, pData, dtypeSize);
    delete[] pData;
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "wb");
    if (fp == nullptr) {
        printf("%s - ERROR - [XIR]: Open output file %s failed\n", GetTime().c_str(), bin_file.c_str());
        return FAILED;
    }
    size_t written = fwrite(inputData, sizeof(uint8_t), static_cast<size_t>(data_size), fp);
    if (written != static_cast<size_t>(data_size)) {
        printf("%s - ERROR - [XIR]: Write output file %s failed\n", GetTime().c_str(), bin_file.c_str());
        fclose(fp);
        return FAILED;
    }
    if (fclose(fp) != 0) {
        printf("%s - ERROR - [XIR]: Close output file %s failed\n", GetTime().c_str(), bin_file.c_str());
        return FAILED;
    }
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    auto op1 = op::InplaceApplyProximalAdagrad("op1");

    std::vector<int64_t> varShape = {4, 4};

    ADD_INPUT(1, var, inDtype, varShape);
    ADD_INPUT(2, accum, inDtype, varShape);
    ADD_CONST_INPUT(3, lr, inDtype, {1}, 0.01f);
    ADD_CONST_INPUT(4, l1, inDtype, {1}, 0.0f);
    ADD_CONST_INPUT(5, l2, inDtype, {1}, 0.0f);
    ADD_INPUT(6, grad, inDtype, varShape);

    ADD_OUTPUT(1, var, inDtype, varShape);
    ADD_OUTPUT(2, accum, inDtype, varShape);

    outputs.push_back(op1);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "e2e_verify_geir_test";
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

    DataType inDtype = DT_FLOAT;

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [XIR]: Start to create session\n", GetTime().c_str());
    ge::Session* session = new (std::nothrow) Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create session success\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Add graph success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: Start to run graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        ge::AscendString error_msg = ge::GEGetErrorMsgV2();
        std::string error_str(error_msg.GetString());
        std::cout << "Error message: " << error_str << std::endl;
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Run graph success\n", GetTime().c_str());

    const int expected_output_num = 2; // var and accum
    int output_num = output.size();
    if (output_num != expected_output_num) {
        printf("%s - ERROR - [XIR]: Expected %d outputs, got %d\n", GetTime().c_str(), expected_output_num, output_num);
        delete session;
        GEFinalize();
        return FAILED;
    }
    for (int i = 0; i < output_num; i++) {
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "output " << i << " shape size = " << output_shape
                  << ", dtype = " << output[i].GetTensorDesc().GetDataType() << std::endl;
        string output_file = "./geir_output_" + std::to_string(i) + ".bin";
        uint8_t* output_data = output[i].GetData();
        uint32_t data_size = output_shape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        if (data_size == 0) {
            printf("%s - ERROR - [XIR]: Output %d data size is 0\n", GetTime().c_str(), i);
            delete session;
            GEFinalize();
            return FAILED;
        }
        ret = WriteDataToFile(output_file, data_size, output_data);
        if (ret != SUCCESS) {
            printf("%s - ERROR - [XIR]: Write output data failed\n", GetTime().c_str());
            delete session;
            GEFinalize();
            return FAILED;
        }
    }

    printf("%s - INFO - [XIR]: GE IR pathway verification PASSED\n", GetTime().c_str());

    delete session;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize success\n", GetTime().c_str());
    return SUCCESS;
}
