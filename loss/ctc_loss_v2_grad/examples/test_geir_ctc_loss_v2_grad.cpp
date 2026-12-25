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
#include "../op_graph/ctc_loss_v2_grad_proto.h"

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
    Graph graph("ctc_loss_v2_grad_aicpu");
    std::vector<Operator> inputs;
    std::vector<Tensor> tensors;
    op::CTCLossV2Grad node("ctc_loss_v2_grad");
    const double upstream[] = {1};
    node.set_input_grad_out(AddInput(inputs, tensors, "grad_out", DT_DOUBLE, {1}, upstream));
    const double logHalf = std::log(0.5);
    const double probabilities[] = {logHalf, logHalf};
    const int64_t target[] = {1};
    const int64_t length[] = {1};
    node.set_input_log_probs(AddInput(inputs, tensors, "log_probs", DT_DOUBLE, {1, 1, 2}, probabilities));
    node.set_input_targets(AddInput(inputs, tensors, "targets", DT_INT64, {1}, target));
    node.set_input_input_lengths(AddInput(inputs, tensors, "input_lengths", DT_INT64, {1}, length));
    node.set_input_target_lengths(AddInput(inputs, tensors, "target_lengths", DT_INT64, {1}, length));
    const double loss[] = {-logHalf};
    const auto negInf = -std::numeric_limits<double>::infinity();
    const double alpha[] = {logHalf, logHalf, negInf, negInf, negInf, negInf, negInf, negInf};
    node.set_input_neg_log_likelihood(AddInput(inputs, tensors, "neg_log_likelihood", DT_DOUBLE, {1}, loss));
    node.set_input_log_alpha(AddInput(inputs, tensors, "log_alpha", DT_DOUBLE, {1, 1, 8}, alpha));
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
    const bool output0Matches = CheckOutput<double>(outputs[0], "grad", {0.5, -0.5});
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
