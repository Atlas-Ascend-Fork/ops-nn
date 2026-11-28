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
#include <cstring>
#include <iostream>
#include <map>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "../../../op_graph/add_layer_norm_quant_proto.h"

namespace {
constexpr int64_t ROWS = 2;
constexpr int64_t WIDTH = 128;
constexpr size_t INPUT_COUNT = 4;
const std::array<const char*, INPUT_COUNT> NAMES = {"x1", "x2", "gamma", "beta"};

std::vector<ge::Tensor> MakeInputs()
{
    std::vector<ge::Tensor> tensors;
    for (size_t index = 0; index < INPUT_COUNT; ++index) {
        const std::vector<int64_t> dims = index < 2 ? std::vector<int64_t>{ROWS, WIDTH} : std::vector<int64_t>{WIDTH};
        ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, ge::DT_FLOAT);
        desc.SetPlacement(ge::kPlacementHost);
        std::vector<float> values(index < 2 ? ROWS * WIDTH : WIDTH);
        for (size_t i = 0; i < values.size(); ++i) {
            const int pattern = static_cast<int>((i * (index + 3) + i / WIDTH) % 17) - 8;
            values[i] = (index == 2 ? 1.0F : 0.0F) + pattern * 0.125F;
        }
        tensors.emplace_back(desc, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(float));
    }
    return tensors;
}

bool Run(ge::Session& session, uint32_t id, bool explicitDefaults, const std::vector<ge::Tensor>& inputs,
         std::vector<ge::Tensor>& outputs)
{
    ge::Graph graph(explicitDefaults ? "explicit_defaults" : "omitted_defaults");
    ge::op::AddLayerNormQuant op("norm");
    std::vector<ge::Operator> nodes;
    for (size_t i = 0; i < inputs.size(); ++i) {
        auto data = ge::op::Data(NAMES[i]).set_attr_index(static_cast<int64_t>(i));
        data.update_input_desc_x(inputs[i].GetTensorDesc());
        data.update_output_desc_y(inputs[i].GetTensorDesc());
        op.SetInput(NAMES[i], data);
        nodes.push_back(data);
    }
    if (explicitDefaults) {
        op.set_attr_quant_mode("dynamic");
        op.set_attr_epsilon(1e-5F);
        op.set_attr_additional_output(false);
        op.set_attr_div_mode(true);
    }
    graph.SetInputs(nodes).SetOutputs(std::vector<ge::Operator>{op});
    return session.AddGraph(id, graph) == ge::SUCCESS && session.RunGraph(id, inputs, outputs) == ge::SUCCESS;
}

bool Matches(const ge::Tensor& lhs, const ge::Tensor& rhs, ge::DataType dtype, const std::vector<int64_t>& shape,
             size_t bytes)
{
    for (const ge::Tensor* tensor : {&lhs, &rhs}) {
        const auto desc = tensor->GetTensorDesc();
        if (desc.GetShape().GetDims() != shape || desc.GetDataType() != dtype || tensor->GetSize() != bytes ||
            tensor->GetData() == nullptr) {
            return false;
        }
    }
    return std::memcmp(lhs.GetData(), rhs.GetData(), bytes) == 0;
}

bool Check()
{
    std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    const auto inputs = MakeInputs();
    std::vector<ge::Tensor> omitted;
    std::vector<ge::Tensor> explicitValues;
    if (!Run(session, 0, false, inputs, omitted) || !Run(session, 1, true, inputs, explicitValues) ||
        omitted.size() != 5 || explicitValues.size() != 5) {
        return false;
    }
    // Without scales2 and with additional_output=false, only y1 and out_scales1 carry defined values.
    return Matches(omitted[0], explicitValues[0], ge::DT_INT8, {ROWS, WIDTH}, ROWS * WIDTH) &&
           Matches(omitted[3], explicitValues[3], ge::DT_FLOAT, {ROWS}, ROWS * sizeof(float));
}
} // namespace

int main()
{
    const std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        return 1;
    }
    const bool matched = Check();
    const auto finalized = ge::GEFinalize();
    std::cout << "GE default attributes, y1 and out_scales1: " << (matched ? "PASS" : "FAIL") << std::endl;
    return matched && finalized == ge::SUCCESS ? 0 : 1;
}
