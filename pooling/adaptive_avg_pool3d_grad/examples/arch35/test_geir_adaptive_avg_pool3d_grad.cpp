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
 * \file test_geir_adaptive_avg_pool3d_grad.cpp
 * \brief AdaptiveAvgPool3dGrad GE IR example for Ascend950PR/Ascend950DT
 */

#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "graph/operator.h"
#include "graph/operator_reg.h"
#include "nn_other.h"
#include "tensor.h"
#include "types.h"
#include "../../op_graph/adaptive_avg_pool3d_grad_proto.h"

namespace {
constexpr int32_t K_FAILED = -1;
constexpr int32_t K_SUCCESS = 0;
constexpr uint32_t K_DEVICE_ID = 0;
constexpr size_t K_TIME_BUF_SIZE = 64;

std::string GetTime()
{
    time_t now;
    time(&now);
    char buf[K_TIME_BUF_SIZE] = {0};
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S,000", localtime(&now));
    return buf;
}

uint32_t GetDataTypeSize(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_BOOL:
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return static_cast<uint32_t>(sizeof(uint8_t));
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return static_cast<uint32_t>(sizeof(uint16_t));
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return static_cast<uint32_t>(sizeof(uint32_t));
        case ge::DT_DOUBLE:
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return static_cast<uint32_t>(sizeof(uint64_t));
        default:
            return 0U;
    }
}

template <typename T>
int32_t GenTensorData(const std::vector<int64_t>& shape, ge::Tensor& tensor, ge::TensorDesc& desc, T value)
{
    desc.SetRealDimCnt(shape.size());
    size_t size = 1;
    for (auto dim : shape) {
        size *= static_cast<size_t>(dim);
    }
    std::vector<T> data(size, value);
    // ge::Tensor(desc, data, size) deep-copies the buffer, so the local vector can go out of scope.
    tensor = ge::Tensor(desc, static_cast<const uint8_t*>(static_cast<const void*>(data.data())), size * sizeof(T));
    return K_SUCCESS;
}

int32_t WriteDataToFile(const std::string& file, uint64_t size, const uint8_t* data)
{
    std::ofstream ofs(file, std::ios::binary);
    if (!ofs.is_open()) {
        return K_FAILED;
    }
    ofs.write(static_cast<const char*>(static_cast<const void*>(data)), static_cast<std::streamsize>(size));
    return K_SUCCESS;
}

void PrintOutputValue(const ge::Tensor& output, size_t index)
{
    const uint8_t* outputData = output.GetData();
    int64_t shapeSize = output.GetTensorDesc().GetShape().GetShapeSize();
    ge::DataType outputDtype = output.GetTensorDesc().GetDataType();
    if (outputDtype == ge::DT_FLOAT) {
        const float* result = static_cast<const float*>(static_cast<const void*>(outputData));
        for (int64_t j = 0; j < shapeSize; ++j) {
            printf("result[%ld] is: %f\n", j, result[j]);
        }
    } else {
        printf("output %zu dtype is %d, skip printing values\n", index, static_cast<int32_t>(outputDtype));
    }
}

int32_t SaveOutput(const std::vector<ge::Tensor>& output, const std::string& filePrefix)
{
    for (size_t i = 0; i < output.size(); ++i) {
        std::string outputFile = filePrefix + std::to_string(i) + ".bin";
        const uint8_t* outputData = output[i].GetData();
        int64_t shapeSize = output[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t typeSize = GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        if (typeSize == 0U) {
            printf("%s - ERROR - [XIR]: Output %zu has unsupported dtype\n", GetTime().c_str(), i);
            return K_FAILED;
        }
        if (WriteDataToFile(outputFile, static_cast<uint64_t>(shapeSize) * typeSize, outputData) != K_SUCCESS) {
            printf("%s - ERROR - [XIR]: Write output data failed\n", GetTime().c_str());
            return K_FAILED;
        }
        PrintOutputValue(output[i], i);
    }
    return K_SUCCESS;
}

// Graph: Data(y_grad) and Data(x) -> AdaptiveAvgPool3dGrad -> x_grad
int32_t CreateOppInGraph(std::vector<ge::Tensor>& input, std::vector<ge::Operator>& graphInputs,
                         std::vector<ge::Operator>& graphOutputs, ge::Graph& graph)
{
    int32_t ret = K_SUCCESS;
    auto adaptiveAvgPool3dGrad = ge::op::AdaptiveAvgPool3dGrad("adaptive_avg_pool3d_grad");

    // y_grad is the gradient of the forward output, shape (N, C, D_out, H_out, W_out)
    std::vector<int64_t> yGradShape = {1, 2, 2, 2, 2};
    // x is the forward input, shape (N, C, D, H, W)
    std::vector<int64_t> xShape = {1, 2, 4, 4, 4};
    // x_grad is the gradient of the forward input, same shape as x
    std::vector<int64_t> xGradShape = {1, 2, 4, 4, 4};

    auto placeholder1 = ge::op::Data("placeholder1").set_attr_index(0);
    ge::TensorDesc placeholder1Desc = ge::TensorDesc(ge::Shape(yGradShape), ge::FORMAT_ND, ge::DT_FLOAT);
    placeholder1Desc.SetPlacement(ge::kPlacementHost);
    placeholder1Desc.SetFormat(ge::FORMAT_ND);
    ge::Tensor tensor1;
    ret = GenTensorData(yGradShape, tensor1, placeholder1Desc, 1.0f);
    if (ret != K_SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return K_FAILED;
    }
    placeholder1.update_input_desc_x(placeholder1Desc);
    placeholder1.update_output_desc_y(placeholder1Desc);
    input.push_back(tensor1);
    graph.AddOp(placeholder1);
    adaptiveAvgPool3dGrad.set_input_y_grad(placeholder1);
    adaptiveAvgPool3dGrad.update_input_desc_y_grad(placeholder1Desc);
    graphInputs.push_back(placeholder1);

    auto placeholder2 = ge::op::Data("placeholder2").set_attr_index(1);
    ge::TensorDesc placeholder2Desc = ge::TensorDesc(ge::Shape(xShape), ge::FORMAT_ND, ge::DT_FLOAT);
    placeholder2Desc.SetPlacement(ge::kPlacementHost);
    placeholder2Desc.SetFormat(ge::FORMAT_ND);
    ge::Tensor tensor2;
    ret = GenTensorData(xShape, tensor2, placeholder2Desc, 1.0f);
    if (ret != K_SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return K_FAILED;
    }
    placeholder2.update_input_desc_x(placeholder2Desc);
    placeholder2.update_output_desc_y(placeholder2Desc);
    input.push_back(tensor2);
    graph.AddOp(placeholder2);
    adaptiveAvgPool3dGrad.set_input_x(placeholder2);
    adaptiveAvgPool3dGrad.update_input_desc_x(placeholder2Desc);
    graphInputs.push_back(placeholder2);

    // data_format is an attribute of AdaptiveAvgPool3dGrad
    adaptiveAvgPool3dGrad.set_attr_data_format("NCDHW");

    ge::TensorDesc xGradDesc = ge::TensorDesc(ge::Shape(xGradShape), ge::FORMAT_ND, ge::DT_FLOAT);
    adaptiveAvgPool3dGrad.update_output_desc_x_grad(xGradDesc);
    graphOutputs.push_back(adaptiveAvgPool3dGrad);
    return K_SUCCESS;
}
} // namespace

int main()
{
    printf("%s - INFO - [XIR]: Start AdaptiveAvgPool3dGrad GEIR example\n", GetTime().c_str());

    std::map<ge::AscendString, ge::AscendString> globalOptions = {
        {"ge.exec.deviceId", std::to_string(K_DEVICE_ID).c_str()},
        {"ge.graphRunMode", "1"},
    };
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: GEInitialize failed\n", GetTime().c_str());
        return K_FAILED;
    }

    ge::Graph graph("adaptive_avg_pool3d_grad_graph");
    std::vector<ge::Tensor> input;
    std::vector<ge::Operator> graphInputs;
    std::vector<ge::Operator> graphOutputs;
    if (CreateOppInGraph(input, graphInputs, graphOutputs, graph) != K_SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        ge::GEFinalize();
        return K_FAILED;
    }
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    std::map<ge::AscendString, ge::AscendString> sessionOptions;
    auto session = std::make_unique<ge::Session>(sessionOptions);
    const uint32_t graphId = 0;
    std::map<ge::AscendString, ge::AscendString> graphOptions;
    if (session->AddGraph(graphId, graph, graphOptions) != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: AddGraph failed\n", GetTime().c_str());
        ge::GEFinalize();
        return K_FAILED;
    }

    std::vector<ge::Tensor> output;
    if (session->RunGraph(graphId, input, output) != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: RunGraph failed\n", GetTime().c_str());
        ge::GEFinalize();
        return K_FAILED;
    }
    printf("%s - INFO - [XIR]: RunGraph success\n", GetTime().c_str());

    if (SaveOutput(output, "./adaptive_avg_pool3d_grad_npu_output_") != K_SUCCESS) {
        ge::GEFinalize();
        return K_FAILED;
    }

    session.reset();
    if (ge::GEFinalize() != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: GEFinalize failed\n", GetTime().c_str());
        return K_FAILED;
    }
    printf("%s - INFO - [XIR]: AdaptiveAvgPool3dGrad GEIR example success\n", GetTime().c_str());
    return K_SUCCESS;
}
