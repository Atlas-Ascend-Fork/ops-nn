/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_ACTIVE_ROTATED_FILTER_EXAMPLE_H
#define OPS_ACTIVE_ROTATED_FILTER_EXAMPLE_H

#include <algorithm>
#include <cmath>
#include <string>
#include <type_traits>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
#include "array_ops.h"
#include "ge_api.h"

namespace aicpu_example {
constexpr double OUTPUT_ABS_TOLERANCE = 1e-6;

inline void CheckStatus(ge::Status status, const char* operation)
{
    if (status != ge::SUCCESS) {
        const auto error = ge::GEGetErrorMsgV2();
        const char* message = error.GetString();
        throw std::runtime_error(std::string(operation ? operation : "GE operation") +
                                 " failed, status=" + std::to_string(status) + " " + (message ? message : ""));
    }
}

class GraphExample {
public:
    template <typename T>
    ge::op::Data Input(const char* name, const std::vector<int64_t>& dims, ge::DataType type,
                       std::initializer_list<T> values)
    {
        ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, type);
        desc.SetRealDimCnt(dims.size());
        desc.SetPlacement(ge::kPlacementHost);
        ge::Tensor tensor(desc);
        CheckStatus(tensor.SetData(static_cast<const uint8_t*>(static_cast<const void*>(values.begin())),
                                   values.size() * sizeof(T)),
                    "SetData");
        auto data = ge::op::Data(name).set_attr_index(inputs_.size());
        CheckStatus(data.update_input_desc_x(desc), "Data input description");
        CheckStatus(data.update_output_desc_y(desc), "Data output description");
        inputs_.push_back(tensor);
        nodes_.push_back(data);
        return data;
    }

    void Execute(ge::Operator op, const std::vector<ge::TensorDesc>& descs)
    {
        ge::Graph graph("aicpu_example");
        for (auto& node : nodes_) {
            CheckStatus(graph.AddOp(node), "AddOp");
        }
        std::vector<size_t> indices;
        for (size_t i = 0; i < descs.size(); ++i) {
            CheckStatus(op.UpdateOutputDesc(i, descs[i]), "UpdateOutputDesc");
            indices.push_back(i);
        }
        graph.SetInputs(nodes_).SetOutputs(std::vector<std::pair<ge::Operator, std::vector<size_t>>>{{op, indices}});
        std::map<ge::AscendString, ge::AscendString> options;
        ge::Session session(options);
        CheckStatus(session.AddGraph(0, graph), "AddGraph");
        CheckStatus(session.RunGraph(0, inputs_, outputs_), "RunGraph");
        if (outputs_.size() != descs.size()) {
            throw std::runtime_error("Unexpected output count");
        }
        for (size_t i = 0; i < outputs_.size(); ++i) {
            const auto desc = outputs_[i].GetTensorDesc();
            if (descs[i].GetShape().GetDims() != desc.GetShape().GetDims() ||
                descs[i].GetDataType() != desc.GetDataType()) {
                throw std::runtime_error("Unexpected output shape or type");
            }
        }
    }

    template <typename T>
    void Expect(size_t index, std::initializer_list<T> expected) const
    {
        const auto& output = outputs_.at(index);
        if (!output.GetData() || expected.size() > output.GetSize() / sizeof(T)) {
            throw std::runtime_error("Incomplete output");
        }
        for (size_t i = 0; i < expected.size(); ++i) {
            T actual{};
            static_assert(std::is_trivially_copyable<T>::value, "Expected a trivially copyable tensor element");
            auto* bytes = static_cast<uint8_t*>(static_cast<void*>(&actual));
            std::copy_n(output.GetData() + i * sizeof(T), sizeof(T), bytes);
            std::cout << "output[" << index << "][" << i << "] = " << actual << std::endl;
            if (!(std::abs(actual - expected.begin()[i]) <= OUTPUT_ABS_TOLERANCE)) {
                throw std::runtime_error("Incorrect output value");
            }
        }
    }

private:
    std::vector<ge::Operator> nodes_;
    std::vector<ge::Tensor> inputs_;
    std::vector<ge::Tensor> outputs_;
};

inline int Run(void (*example)(GraphExample&))
{
    std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    const auto status = ge::GEInitialize(options);
    if (status != ge::SUCCESS) {
        std::cerr << "GEInitialize failed, status=" << status << std::endl;
        return 1;
    }
    int result = 0;
    try {
        GraphExample graph;
        example(graph);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        result = 1;
    }
    return ge::GEFinalize() == ge::SUCCESS ? result : 1;
}
} // namespace aicpu_example

#endif // OPS_ACTIVE_ROTATED_FILTER_EXAMPLE_H
