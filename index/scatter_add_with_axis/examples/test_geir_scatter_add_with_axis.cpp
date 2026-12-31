/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>
#include "ge_api.h"
#include "ge_api_types.h"
#include "graph.h"
#include "tensor.h"
#include "../op_graph/scatter_add_with_axis_proto.h"

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge

namespace {
constexpr int64_t kRows = 2;
constexpr int64_t kColumns = 3;
constexpr size_t kElements = kRows * kColumns;
using Options = std::map<ge::AscendString, ge::AscendString>;

template <typename T>
ge::op::Data AddInput(const char* name, ge::DataType type, const std::array<T, kElements>& values,
                      std::vector<ge::Tensor>& inputs)
{
    ge::TensorDesc desc(ge::Shape({kRows, kColumns}), ge::FORMAT_ND, type);
    desc.SetPlacement(ge::kPlacementHost);
    auto data = ge::op::Data(name).set_attr_index(static_cast<int64_t>(inputs.size()));
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    inputs.emplace_back(desc, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(T));
    return data;
}

bool RunGraph()
{
    std::vector<ge::Tensor> inputs;
    auto var = AddInput<float>("var", ge::DT_FLOAT, {10, 20, 30, 40, 50, 60}, inputs);
    auto indices = AddInput<int64_t>("indices", ge::DT_INT64, {1, 1, -1, -3, 2, 2}, inputs);
    auto updates = AddInput<float>("updates", ge::DT_FLOAT, {1, 2, 3, 4, 5, 6}, inputs);
    auto op = ge::op::ScatterAddWithAxis("scatter_add_with_axis");
    op.set_input_var(var).set_input_indices(indices).set_input_updates(updates).set_attr_axis(-1);
    ge::Graph graph("scatter_add_with_axis_graph");
    std::vector<ge::Operator> graphInputs = {var, indices, updates};
    std::vector<ge::Operator> graphOutputs = {op};
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    ge::Session session(Options{});
    std::vector<ge::Tensor> outputs;
    if (session.AddGraph(0, graph) != ge::SUCCESS || session.RunGraph(0, inputs, outputs) != ge::SUCCESS) {
        std::cerr << "Failed to run ScatterAddWithAxis graph" << std::endl;
        return false;
    }
    const std::array<float, kElements> expected = {10, 23, 33, 44, 50, 71};
    if (outputs.size() != 1 || outputs[0].GetData() == nullptr ||
        outputs[0].GetSize() != expected.size() * sizeof(float) ||
        outputs[0].GetTensorDesc().GetDataType() != ge::DT_FLOAT ||
        outputs[0].GetTensorDesc().GetShape().GetDims() != std::vector<int64_t>{kRows, kColumns}) {
        std::cerr << "Unexpected output tensor" << std::endl;
        return false;
    }
    const auto* result = reinterpret_cast<const float*>(outputs[0].GetData());
    std::cout << "ScatterAddWithAxis output";
    for (size_t i = 0; i < expected.size(); ++i) {
        std::cout << " " << result[i];
        if (result[i] != expected[i]) {
            std::cerr << " Expected " << expected[i] << " at index " << i << std::endl;
            return false;
        }
    }
    std::cout << std::endl;
    return true;
}
} // namespace

int main()
{
    const Options options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed" << std::endl;
        return 1;
    }
    const bool success = RunGraph();
    const auto status = ge::GEFinalize();
    return success && status == ge::SUCCESS ? 0 : 1;
}
