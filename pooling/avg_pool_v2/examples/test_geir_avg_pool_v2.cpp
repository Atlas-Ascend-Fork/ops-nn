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
#include "../op_graph/avg_pool_v2_proto.h"

namespace {
using namespace ge;

template <typename T, size_t N>
Operator& AddInput(std::vector<Operator>& inputs, std::vector<Tensor>& tensors, const char* name, DataType dtype,
                   const std::vector<int64_t>& dims, const T (&values)[N])
{
    TensorDesc desc(Shape(dims), FORMAT_NHWC, dtype);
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
    if (dtype != DT_DOUBLE || output.GetSize() != expected.size() * sizeof(T)) {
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
    Graph graph("avg_pool_v2_aicpu");
    std::vector<Operator> inputs;
    std::vector<Tensor> tensors;
    op::AvgPoolV2 node("avg_pool_v2");
    const double x[] = {1, 10, 3, 20, 5, 30, 7, 40};
    node.set_input_x(AddInput(inputs, tensors, "x", DT_DOUBLE, {1, 2, 2, 2}, x));
    node.set_attr_ksize({1, 2, 2, 1});
    node.set_attr_strides({1, 1, 1, 1});
    node.set_attr_padding_mode("SAME");
    node.set_attr_data_format("NHWC");
    node.set_attr_divisor_override(2);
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
    const bool output0Matches = CheckOutput<double>(outputs[0], "y", {8, 50, 5, 30, 6, 35, 3.5, 20});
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
