/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <vector>

#include "securec.h"
#include "ge/ge_api.h"
#include "graph/operator_factory.h"
#include "../op_graph/unique_consecutive_proto.h"

namespace {
constexpr uint32_t VALUES_GRAPH_ID = 0;
constexpr uint32_t COUNTS_GRAPH_ID = 1;
constexpr size_t VALUES_OUTPUT_COUNT = 1;
constexpr size_t ALL_OUTPUT_COUNT = 3;

template <typename T>
bool CheckTensor(const ge::Tensor& tensor, ge::DataType dtype, const std::vector<T>& expected)
{
    if (tensor.GetTensorDesc().GetDataType() != dtype ||
        tensor.GetTensorDesc().GetShape().GetDims() != std::vector<int64_t>{static_cast<int64_t>(expected.size())} ||
        tensor.GetData() == nullptr || tensor.GetSize() < expected.size() * sizeof(T)) {
        std::cerr << "Unexpected output dtype, shape or buffer size" << std::endl;
        return false;
    }
    std::vector<T> actualValues;
    std::cout << "Output " << (dtype == ge::DT_INT64 ? "DT_INT64" : "DT_FLOAT") << " [";
    for (size_t i = 0; i < expected.size(); ++i) {
        T actual;
        if (memcpy_s(&actual, sizeof(actual), tensor.GetData() + i * sizeof(T), sizeof(T)) != EOK) {
            std::cerr << "Failed to copy output at index " << i << std::endl;
            return false;
        }
        actualValues.push_back(actual);
        std::cout << (i == 0 ? "" : ", ") << actual;
    }
    std::cout << "]" << std::endl;
    if (actualValues != expected) {
        std::cerr << "Output values differ from the expected tensor" << std::endl;
        return false;
    }
    return true;
}

bool RunCase(ge::Session& session, uint32_t graphId, bool withInverseAndCounts)
{
    const std::vector<float> values = {3.0F, 3.0F, 1.0F, 3.0F};
    ge::TensorDesc desc(ge::Shape({static_cast<int64_t>(values.size())}), ge::FORMAT_ND, ge::DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetRealDimCnt(1);
    ge::Tensor input(desc, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
    auto data = ge::OperatorFactory::CreateOperator("x", "Data");
    data.SetAttr("index", static_cast<int64_t>(0));
    if (data.UpdateInputDesc("x", desc) != ge::SUCCESS || data.UpdateOutputDesc("y", desc) != ge::SUCCESS) {
        std::cerr << "Failed to set Data tensor descriptors" << std::endl;
        return false;
    }
    auto unique = ge::op::UniqueConsecutive("unique")
                      .set_input_x(data)
                      .set_attr_axis(1000)
                      .set_attr_return_idx(withInverseAndCounts)
                      .set_attr_return_counts(withInverseAndCounts)
                      .set_attr_out_idx(ge::DT_INT64);
    ge::Graph graph(withInverseAndCounts ? "unique_with_inverse_counts" : "unique_values_only");
    std::vector<ge::Operator> graphInputs{data};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> graphOutputs{
        {unique, withInverseAndCounts ? std::vector<size_t>{0, 1, 2} : std::vector<size_t>{0}}};
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);
    if (session.AddGraph(graphId, graph) != ge::SUCCESS) {
        std::cerr << "AddGraph failed for graph " << graphId << std::endl;
        return false;
    }
    std::vector<ge::Tensor> inputs{input};
    std::vector<ge::Tensor> outputs;
    if (session.RunGraph(graphId, inputs, outputs) != ge::SUCCESS) {
        std::cerr << "RunGraph failed for graph " << graphId << std::endl;
        return false;
    }
    const size_t expectedOutputs = withInverseAndCounts ? ALL_OUTPUT_COUNT : VALUES_OUTPUT_COUNT;
    if (outputs.size() != expectedOutputs || !CheckTensor<float>(outputs[0], ge::DT_FLOAT, {3.0F, 1.0F, 3.0F})) {
        return false;
    }
    if (withInverseAndCounts && (!CheckTensor<int64_t>(outputs[1], ge::DT_INT64, {0, 0, 1, 2}) ||
                                 !CheckTensor<int64_t>(outputs[2], ge::DT_INT64, {2, 1, 1}))) {
        return false;
    }
    std::cout << (withInverseAndCounts ? "values + inverse + counts" : "values only") << ": PASS" << std::endl;
    return true;
}
} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> options{{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed" << std::endl;
        return 1;
    }
    bool passed = false;
    {
        // Destroy the session before GEFinalize.
        std::map<ge::AscendString, ge::AscendString> sessionOptions;
        ge::Session session(sessionOptions);
        const bool valuesPassed = RunCase(session, VALUES_GRAPH_ID, false);
        const bool countsPassed = RunCase(session, COUNTS_GRAPH_ID, true);
        passed = valuesPassed && countsPassed;
    }
    if (ge::GEFinalize() != ge::SUCCESS) {
        std::cerr << "GEFinalize failed" << std::endl;
        return 1;
    }
    return passed ? 0 : 1;
}
