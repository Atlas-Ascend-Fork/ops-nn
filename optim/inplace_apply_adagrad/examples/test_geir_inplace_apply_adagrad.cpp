/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

#include "nn_other.h"
#include "../op_graph/inplace_apply_adagrad_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;
#define ADD_INPUT(inputIndex, inputName, inputDtype, inputShape)                                                  \
    vector<int64_t> placeholder##inputIndex##_shape = inputShape;                                                 \
    auto placeholder##inputIndex = op::Data("placeholder" #inputIndex).set_attr_index(0);                         \
    TensorDesc placeholder##inputIndex##_desc = TensorDesc(ge::Shape(placeholder##inputIndex##_shape), FORMAT_ND, \
                                                           inputDtype);                                           \
    placeholder##inputIndex##_desc.SetPlacement(ge::kPlacementHost);                                              \
    placeholder##inputIndex##_desc.SetFormat(FORMAT_ND);                                                          \
    Tensor tensor_placeholder##inputIndex;                                                                        \
    ret = GenOnesDataTyped(placeholder##inputIndex##_shape, tensor_placeholder##inputIndex,                       \
                           placeholder##inputIndex##_desc, inputDtype);                                           \
    if (ret != SUCCESS) {                                                                                         \
        LOG_PRINT("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                         \
        return FAILED;                                                                                            \
    }                                                                                                             \
    placeholder##inputIndex.update_input_desc_x(placeholder##inputIndex##_desc);                                  \
    placeholder##inputIndex.update_output_desc_y(placeholder##inputIndex##_desc);                                 \
    input.push_back(tensor_placeholder##inputIndex);                                                              \
    graph.AddOp(placeholder##inputIndex);                                                                         \
    inplaceApplyAdagrad1.set_input_##inputName(placeholder##inputIndex);                                          \
    inputs.push_back(placeholder##inputIndex)

#define ADD_CONST_INPUT(inputIndex, inputName, inputDtype, inputShape)                                                 \
    vector<int64_t> placeholder##inputIndex##_shape = inputShape;                                                      \
    auto placeholder##inputIndex = op::Const("placeholder" #inputIndex);                                               \
    TensorDesc placeholder##inputIndex##_desc = TensorDesc(ge::Shape(placeholder##inputIndex##_shape), FORMAT_ND,      \
                                                           inputDtype);                                                \
    placeholder##inputIndex##_desc.SetPlacement(ge::kPlacementHost);                                                   \
    placeholder##inputIndex##_desc.SetFormat(FORMAT_ND);                                                               \
    Tensor tensor_placeholder##inputIndex;                                                                             \
    ret = GenOnesData(placeholder##inputIndex##_shape, tensor_placeholder##inputIndex, placeholder##inputIndex##_desc, \
                      inputDtype, 2);                                                                                  \
    if (ret != SUCCESS) {                                                                                              \
        LOG_PRINT("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                              \
        return FAILED;                                                                                                 \
    }                                                                                                                  \
    placeholder##inputIndex.SetAttr("value", tensor_placeholder##inputIndex);                                          \
    placeholder##inputIndex.update_output_desc_y(placeholder##inputIndex##_desc);                                      \
    graph.AddOp(placeholder##inputIndex);                                                                              \
    inplaceApplyAdagrad1.set_input_##inputName(placeholder##inputIndex);                                               \
    inplaceApplyAdagrad1.update_input_desc_##inputName(placeholder##inputIndex##_desc);                                \
    inputs.push_back(placeholder##inputIndex);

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

float HalfToFloat(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000U)) << 16;
    uint32_t exp = (static_cast<uint32_t>(h & 0x7C00U)) >> 10;
    uint32_t mant = static_cast<uint32_t>(h & 0x03FFU);
    uint32_t bits;
    if (exp == 0) {
        bits = sign;
    } else if (exp == 0x1FU) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

float Bf16ToFloat(uint16_t h)
{
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

uint32_t GetDataTypeSize(DataType dt)
{
    uint32_t dilation = 1;
    uint32_t oneByte = 1;
    uint32_t twoByte = 2;
    uint32_t fourByte = 4;
    uint32_t eightByte = 8;

    if (dt == ge::DT_FLOAT) {
        dilation = fourByte;
    } else if (dt == ge::DT_FLOAT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_BF16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_UINT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_UINT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_INT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_UINT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_INT8) {
        dilation = oneByte;
    }
    return dilation;
}

static std::vector<uint8_t*> g_genBuffers;

int32_t GenOnesDataTyped(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                         DataType data_type)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t data_len = size * GetDataTypeSize(data_type);
    uint8_t* pData = new (std::nothrow) uint8_t[data_len];
    if (pData == nullptr) {
        return FAILED;
    }
    g_genBuffers.push_back(pData);
    if (data_type == ge::DT_FLOAT) {
        const uint32_t pattern = 0x3F800000; // 1.0f
        for (size_t i = 0; i < size; ++i) {
            memcpy(pData + i * sizeof(uint32_t), &pattern, sizeof(uint32_t));
        }
    } else if (data_type == ge::DT_FLOAT16) {
        const uint16_t pattern = 0x3C00; // half 1.0
        for (size_t i = 0; i < size; ++i) {
            memcpy(pData + i * sizeof(uint16_t), &pattern, sizeof(uint16_t));
        }
    } else if (data_type == ge::DT_BF16) {
        const uint16_t pattern = 0x3F80; // bfloat16 1.0
        for (size_t i = 0; i < size; ++i) {
            memcpy(pData + i * sizeof(uint16_t), &pattern, sizeof(uint16_t));
        }
    } else {
        return FAILED;
    }
    input_tensor = Tensor(input_tensor_desc, pData, data_len);
    return SUCCESS;
}

int32_t GenOnesData(vector<int64_t> shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc, DataType data_type,
                    int value)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    uint32_t elemSize = GetDataTypeSize(data_type);
    uint32_t data_len = size * elemSize;
    uint8_t* pData = new (std::nothrow) uint8_t[data_len];
    if (pData == nullptr) {
        return FAILED;
    }
    g_genBuffers.push_back(pData);
    memset(pData, 0, data_len);
    size_t copySize = elemSize < sizeof(value) ? elemSize : sizeof(value);
    for (size_t i = 0; i < size; ++i) {
        memcpy(pData + i * elemSize, &value, copySize);
    }
    input_tensor = Tensor(input_tensor_desc, pData, data_len);
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "w");
    if (fp == nullptr) {
        LOG_PRINT("%s - ERROR - [XIR]: Open file %s failed\n", GetTime().c_str(), bin_file.c_str());
        return FAILED;
    }
    size_t written = fwrite(inputData, sizeof(uint8_t), data_size, fp);
    if (written != data_size) {
        LOG_PRINT("%s - ERROR - [XIR]: Write file %s failed\n", GetTime().c_str(), bin_file.c_str());
        fclose(fp);
        return FAILED;
    }
    fclose(fp);
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    // Add single operator definition to graph
    auto inplaceApplyAdagrad1 = op::InplaceApplyAdagrad("inplaceApplyAdagrad1");

    // Set tensor shapes: var/accum/grad are [2,3], lr is scalar []
    std::vector<int64_t> tensorShape = {2, 3};
    std::vector<int64_t> scalarShape = {};

    ADD_INPUT(1, var, inDtype, tensorShape);
    ADD_INPUT(2, accum, inDtype, tensorShape);
    ADD_INPUT(3, lr, inDtype, scalarShape);
    ADD_INPUT(4, grad, inDtype, tensorShape);

    // Set optional attributes
    inplaceApplyAdagrad1.set_attr_update_slots(true);
    inplaceApplyAdagrad1.set_attr_use_locking(false);

    outputs.push_back(inplaceApplyAdagrad1);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_irrun_test";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    LOG_PRINT("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - INFO - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    DataType inDtype = DT_BF16;

    ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {

    };
    LOG_PRINT("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session* session = new (std::nothrow) Session(build_options);

    if (session == nullptr) {
        LOG_PRINT("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());
    LOG_PRINT("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {

    };
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Session add ir compute graph to ir session failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }

    LOG_PRINT("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());
    LOG_PRINT("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());
    LOG_PRINT("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - INFO - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    int input_num = input.size();
    for (int i = 0; i < input_num; i++) {
        LOG_PRINT("input %d dtype : %d\n", i, static_cast<int>(input[i].GetTensorDesc().GetDataType()));
        string input_file = "./tc_ge_irrun_test_0008_npu_input_" + std::to_string(i) + ".bin";
        uint8_t* input_data_i = input[i].GetData();
        int64_t input_shape = input[i].GetTensorDesc().GetShape().GetShapeSize();
        LOG_PRINT("this is %dth input, input shape size = %ld\n", i, static_cast<long>(input_shape));
        uint32_t data_size = input_shape * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        WriteDataToFile((const char*)input_file.c_str(), data_size, input_data_i);
    }

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        DataType outDtype = output[i].GetTensorDesc().GetDataType();
        LOG_PRINT("output %d dtype : %d\n", i, static_cast<int>(outDtype));
        string output_file = "./tc_ge_irrun_test_0008_npu_output_" + std::to_string(i) + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        LOG_PRINT("this is %dth output, output shape size = %ld\n", i, static_cast<long>(output_shape));
        uint32_t data_size = output_shape * GetDataTypeSize(outDtype);
        WriteDataToFile((const char*)output_file.c_str(), data_size, output_data_i);
        if (outDtype == ge::DT_FLOAT) {
            const float* resultData = reinterpret_cast<const float*>(output_data_i);
            for (int64_t j = 0; j < output_shape; j++) {
                LOG_PRINT("result[%ld] is: %f\n", static_cast<long>(j), resultData[j]);
            }
        } else if (outDtype == ge::DT_FLOAT16) {
            const uint16_t* resultData = reinterpret_cast<const uint16_t*>(output_data_i);
            for (int64_t j = 0; j < output_shape; j++) {
                LOG_PRINT("result[%ld] is: %f\n", static_cast<long>(j), HalfToFloat(resultData[j]));
            }
        } else if (outDtype == ge::DT_BF16) {
            const uint16_t* resultData = reinterpret_cast<const uint16_t*>(output_data_i);
            for (int64_t j = 0; j < output_shape; j++) {
                LOG_PRINT("result[%ld] is: %f\n", static_cast<long>(j), Bf16ToFloat(resultData[j]));
            }
        }
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::string error_str(error_msg.GetString());
    LOG_PRINT("Error message: %s\n", error_str.c_str());
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::string warning_str(warning_msg.GetString());
    LOG_PRINT("Warning message: %s\n", warning_str.c_str());
    LOG_PRINT("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        LOG_PRINT("%s - INFO - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        delete session;
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    delete session;
    for (uint8_t* buf : g_genBuffers) {
        delete[] buf;
    }
    g_genBuffers.clear();
    return SUCCESS;
}
