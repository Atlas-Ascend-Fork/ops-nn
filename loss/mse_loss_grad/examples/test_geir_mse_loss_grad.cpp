/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ============================================================================
// mse_loss_grad GE IR 图模式调用示例
// 构造 MseLossGrad 单算子图：predict、label、dout 三输入 + reduction 属性，输出 y。
// 本示例仅为构图与调用流程演示，不包含数值正确性验证。
// ============================================================================

#include <new>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"
#include "../op_graph/mse_loss_grad_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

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
    if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16) {
        return 2;
    }
    return 4;
}

// 生成填充常值的 FP32 输入数据
int32_t GenData(const vector<int64_t>& shapes, Tensor& tensor, TensorDesc& desc, float value)
{
    desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (auto d : shapes) {
        size *= d;
    }
    float* pData = new (std::nothrow) float[size];
    if (pData == nullptr) {
        return FAILED;
    }
    for (size_t i = 0; i < size; ++i) {
        pData[i] = value;
    }
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(pData), size * sizeof(float));
    delete[] pData;
    return SUCCESS;
}

int CreateOppInGraph(std::vector<ge::Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                     Graph& graph)
{
    Status ret = SUCCESS;
    std::vector<int64_t> shape = {2, 3};
    DataType dt = DT_FLOAT;

    auto mseLossGrad1 = op::MseLossGrad("mseLossGrad1");
    // reduction 属性：mean/sum/none，默认 mean（输出总和除以元素个数）
    mseLossGrad1.set_attr_reduction("mean");

    // predict
    auto predictData = op::Data("predict").set_attr_index(0);
    TensorDesc predictDesc(ge::Shape(shape), FORMAT_ND, dt);
    Tensor predictTensor;
    ret = GenData(shape, predictTensor, predictDesc, 0.5);
    if (ret != SUCCESS) {
        return FAILED;
    }
    predictData.update_input_desc_x(predictDesc);
    predictData.update_output_desc_y(predictDesc);
    mseLossGrad1.set_input_predict(predictData);
    input.push_back(predictTensor);
    inputs.push_back(predictData);
    graph.AddOp(predictData);

    // label
    auto labelData = op::Data("label").set_attr_index(1);
    TensorDesc labelDesc(ge::Shape(shape), FORMAT_ND, dt);
    Tensor labelTensor;
    ret = GenData(shape, labelTensor, labelDesc, 0.3);
    if (ret != SUCCESS) {
        return FAILED;
    }
    labelData.update_input_desc_x(labelDesc);
    labelData.update_output_desc_y(labelDesc);
    mseLossGrad1.set_input_label(labelData);
    input.push_back(labelTensor);
    inputs.push_back(labelData);
    graph.AddOp(labelData);

    // dout
    auto doutData = op::Data("dout").set_attr_index(2);
    TensorDesc doutDesc(ge::Shape(shape), FORMAT_ND, dt);
    Tensor doutTensor;
    ret = GenData(shape, doutTensor, doutDesc, 1.0);
    if (ret != SUCCESS) {
        return FAILED;
    }
    doutData.update_input_desc_x(doutDesc);
    doutData.update_output_desc_y(doutDesc);
    mseLossGrad1.set_input_dout(doutData);
    input.push_back(doutTensor);
    inputs.push_back(doutData);
    graph.AddOp(doutData);

    // 输出 y 为三输入 broadcast 后的形状
    TensorDesc yDesc(ge::Shape(shape), FORMAT_ND, dt);
    mseLossGrad1.update_output_desc_y(yDesc);

    outputs.push_back(mseLossGrad1);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graphName = "mse_loss_grad_geir_test";
    Graph graph(graphName);
    std::vector<ge::Tensor> input;

    // 1. 初始化GE
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());

    // 2. 构图：MseLossGrad(predict, label, dout) -> y
    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};
    ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Create ir compute graph failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }
    graph.SetInputs(inputs).SetOutputs(outputs);

    // 3. 创建Session并添加计算图
    std::map<AscendString, AscendString> buildOptions = {};
    ge::Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        LOG_PRINT("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        GEFinalize();
        return FAILED;
    }
    uint32_t graphId = 0;
    std::map<AscendString, AscendString> graphOptions = {};
    ret = session->AddGraph(graphId, graph, graphOptions);
    CHECK_RET(ret == SUCCESS,
              LOG_PRINT("%s - ERROR - [XIR]: Session add ir compute graph to ir session failed\n", GetTime().c_str());
              delete session; GEFinalize(); return FAILED);
    LOG_PRINT("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());

    // 4. 执行图
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graphId, input, output);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Run ir compute graph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    // 5. 打印输出结果
    for (size_t i = 0; i < output.size(); i++) {
        int64_t outputShapeSize = output[i].GetTensorDesc().GetShape().GetShapeSize();
        uint8_t* outputData = output[i].GetData();
        float* resultData = reinterpret_cast<float*>(outputData);
        for (int64_t j = 0; j < outputShapeSize; j++) {
            LOG_PRINT("result[%ld] is: %f\n", j, resultData[j]);
        }
    }

    // 6. 清理资源
    delete session;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    LOG_PRINT("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
