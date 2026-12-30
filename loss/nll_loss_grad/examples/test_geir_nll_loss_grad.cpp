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
#include "../op_graph/nll_loss_grad_proto.h"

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
    Graph graph("nll_loss_grad_aicpu");
    std::vector<Operator> inputs;
    std::vector<Tensor> tensors;
    op::NLLLossGrad node("nll_loss_grad");
    const float x[] = {-1, -2, -3, -4};
    const float upstream[] = {2};
    const int64_t targets[] = {0, 1};
    const float weights[] = {1, 3};
    const float totalWeight[] = {4};
    node.set_input_x(AddInput(inputs, tensors, "x", DT_FLOAT, {2, 2}, x));
    node.set_input_y_grad(AddInput(inputs, tensors, "y_grad", DT_FLOAT, {1}, upstream));
    node.set_input_target(AddInput(inputs, tensors, "target", DT_INT64, {2}, targets));
    node.set_input_weight(AddInput(inputs, tensors, "weight", DT_FLOAT, {2}, weights));
    node.set_input_total_weight(AddInput(inputs, tensors, "total_weight", DT_FLOAT, {1}, totalWeight));
    node.set_attr_reduction("mean");
    const std::vector<std::pair<Operator, std::vector<size_t>>> graphOutputs = {{node, {0}}};
    graph.SetInputs(inputs).SetOutputs(graphOutputs);
    const std::map<AscendString, AscendString> options;
    Session session(options);
    std::vector<Tensor> outputs;
    if (session.AddGraph(0, graph, options) != GRAPH_SUCCESS ||
        session.RunGraph(0, tensors, outputs) != GRAPH_SUCCESS) {
        return false;
    }
    if (outputs.size() != 1) {
        return false;
    }
    const bool output0Matches = CheckOutput<float>(outputs[0], "x_grad", {-0.5F, 0, 0, -1.5F});
    return output0Matches;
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
