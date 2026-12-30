/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "../op_graph/rnnt_loss_proto.h"

namespace {
using namespace ge;

template <typename T, size_t N>
Operator& AddInput(std::vector<Operator>& inputs, std::vector<Tensor>& tensors, const char* name, DataType dtype,
                   const std::vector<int64_t>& dims, const T (&values)[N])
{
    TensorDesc desc(Shape(dims), FORMAT_ND, dtype);
    desc.SetPlacement(kPlacementHost);
    auto data = op::Data(name).set_attr_index(inputs.size());
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    inputs.push_back(data);
    tensors.emplace_back(desc, reinterpret_cast<const uint8_t*>(values), sizeof(values));
    return inputs.back();
}

template <typename T>
bool CheckOutput(const Tensor& output, const char* name, const std::vector<T>& expected)
{
    const auto dtype = output.GetTensorDesc().GetDataType();
    std::cout << name << " ("
              << (dtype == DT_DOUBLE ? "DT_DOUBLE" :
                  dtype == DT_FLOAT  ? "DT_FLOAT" :
                                       "unexpected dtype")
              << ')';
    if (dtype != DT_FLOAT || output.GetSize() != expected.size() * sizeof(T)) {
        std::cout << " invalid output descriptor" << std::endl;
        return false;
    }
    const auto* values = reinterpret_cast<const T*>(output.GetData());
    for (size_t i = 0; i < expected.size(); ++i) {
        std::cout << ' ' << values[i];
    }
    std::cout << std::endl;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (values[i] != expected[i] && !(std::abs(values[i] - expected[i]) <= 1e-6)) {
            return false;
        }
    }
    return true;
}

bool Run()
{
    Graph graph("rnnt_loss_aicpu");
    std::vector<Operator> inputs;
    std::vector<Tensor> tensors;
    op::RNNTLoss node("rnnt_loss");
    const float logHalf = std::log(0.5F);
    const float acts[] = {logHalf, logHalf, logHalf, logHalf};
    const int32_t label[] = {1};
    const int32_t length[] = {1};
    node.set_input_acts(AddInput(inputs, tensors, "acts", DT_FLOAT, {1, 1, 2, 2}, acts));
    node.set_input_labels(AddInput(inputs, tensors, "labels", DT_INT32, {1, 1}, label));
    node.set_input_input_lengths(AddInput(inputs, tensors, "input_lengths", DT_INT32, {1}, length));
    node.set_input_label_lengths(AddInput(inputs, tensors, "label_lengths", DT_INT32, {1}, length));
    const std::vector<std::pair<Operator, std::vector<size_t>>> graphOutputs = {{node, {0, 1}}};
    graph.SetInputs(inputs).SetOutputs(graphOutputs);
    const std::map<AscendString, AscendString> options;
    Session session(options);
    std::vector<Tensor> outputs;
    if (session.AddGraph(0, graph, options) != GRAPH_SUCCESS ||
        session.RunGraph(0, tensors, outputs) != GRAPH_SUCCESS) {
        return false;
    }
    if (outputs.size() != 2) {
        return false;
    }
    const bool output0Matches = CheckOutput<float>(outputs[0], "costs", {-2 * logHalf});
    const bool output1Matches = CheckOutput<float>(outputs[1], "grads", {0, -1, -1, 0});
    return output0Matches && output1Matches;
}

void PrintError()
{
    const auto error = GEGetErrorMsgV2();
    if (error.GetString() != nullptr && error.GetString()[0] != '\0') {
        std::cerr << error.GetString() << std::endl;
    }
}
} // namespace

int main()
{
    const std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", "0"}};
    if (ge::GEInitialize(options) != ge::GRAPH_SUCCESS) {
        PrintError();
        return 1;
    }
    const bool passed = Run();
    if (!passed) {
        PrintError();
    }
    const auto status = ge::GEFinalize();
    return passed && status == ge::GRAPH_SUCCESS ? 0 : 1;
}
