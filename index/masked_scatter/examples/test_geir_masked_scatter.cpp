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
#include <string>
#include <vector>
#include "securec.h"
#include "ge/ge_api.h"
#include "ops_proto_math.h"
#include "../op_graph/masked_scatter_proto.h"

namespace {
constexpr int kFailed = -1;
constexpr int kSuccess = 0;
constexpr uint32_t kDeviceId = 0;
constexpr int32_t kMaskIndex = 1;
constexpr int32_t kUpdatesIndex = 2;

template <typename T>
ge::Tensor BuildTensor(const std::vector<int64_t>& shape, ge::DataType dtype, const std::vector<T>& values)
{
    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetRealDimCnt(shape.size());
    return ge::Tensor(desc, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(T));
}

ge::op::Data CreateDataOp(const std::string& name, int32_t index, const ge::Tensor& tensor)
{
    auto data = ge::op::Data(name.c_str()).set_attr_index(index);
    ge::TensorDesc desc = tensor.GetTensorDesc();
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    return data;
}

void CreateGraph(std::vector<ge::Tensor>& inputs, std::vector<ge::Operator>& graphInputs,
                 std::vector<ge::Operator>& graphOutputs, ge::Graph& graph)
{
    // Broadcast the mask across both rows and replace the first element of each row.
    ge::Tensor xTensor = BuildTensor<float>({2, 2}, ge::DT_FLOAT, {1.0F, 2.0F, 3.0F, 4.0F});
    ge::Tensor maskTensor = BuildTensor<uint8_t>({2}, ge::DT_BOOL, {1, 0});
    ge::Tensor updatesTensor = BuildTensor<float>({2}, ge::DT_FLOAT, {10.0F, 20.0F});
    auto x = CreateDataOp("x", 0, xTensor);
    auto mask = CreateDataOp("mask", kMaskIndex, maskTensor);
    auto updates = CreateDataOp("updates", kUpdatesIndex, updatesTensor);
    graph.AddOp(x);
    graph.AddOp(mask);
    graph.AddOp(updates);
    auto op = ge::op::MaskedScatter("masked_scatter");
    op.set_input_x(x);
    op.set_input_mask(mask);
    op.set_input_updates(updates);
    op.update_output_desc_y(ge::TensorDesc(ge::Shape({2, 2}), ge::FORMAT_ND, ge::DT_FLOAT));
    inputs = {xTensor, maskTensor, updatesTensor};
    graphInputs = {x, mask, updates};
    graphOutputs = {op};
}

int CheckOutput(const std::vector<ge::Tensor>& outputs)
{
    const std::vector<float> expected = {10.0F, 2.0F, 20.0F, 4.0F};
    if (outputs.size() != 1 || outputs[0].GetTensorDesc().GetDataType() != ge::DT_FLOAT ||
        outputs[0].GetTensorDesc().GetShape().GetDims() != std::vector<int64_t>{2, 2} ||
        outputs[0].GetData() == nullptr || outputs[0].GetSize() < expected.size() * sizeof(float)) {
        std::cerr << "Unexpected output count, dtype, shape or buffer size" << std::endl;
        return kFailed;
    }

    std::vector<float> actual(expected.size());
    const size_t bytes = actual.size() * sizeof(float);
    if (memcpy_s(actual.data(), bytes, outputs[0].GetData(), bytes) != EOK) {
        std::cerr << "Failed to copy output" << std::endl;
        return kFailed;
    }
    std::cout << "Output DT_FLOAT [";
    for (size_t i = 0; i < actual.size(); ++i) {
        std::cout << (i == 0 ? "" : ", ") << actual[i];
    }
    std::cout << "]" << std::endl;
    if (actual != expected) {
        std::cerr << "Unexpected MaskedScatter output" << std::endl;
        return kFailed;
    }
    std::cout << "MaskedScatter broadcast: PASS" << std::endl;
    return kSuccess;
}

int RunExample()
{
    ge::Graph graph("masked_scatter_graph");
    std::vector<ge::Tensor> inputs;
    std::vector<ge::Operator> graphInputs;
    std::vector<ge::Operator> graphOutputs;
    CreateGraph(inputs, graphInputs, graphOutputs, graph);
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    std::map<ge::AscendString, ge::AscendString> sessionOptions;
    ge::Session session(sessionOptions);
    if (session.AddGraph(0, graph) != ge::SUCCESS) {
        std::cerr << "AddGraph failed" << std::endl;
        return kFailed;
    }

    std::vector<ge::Tensor> outputs;
    if (session.RunGraph(0, inputs, outputs) != ge::SUCCESS) {
        std::cerr << "RunGraph failed" << std::endl;
        return kFailed;
    }

    return CheckOutput(outputs);
}
} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> globalOptions = {
        {"ge.exec.deviceId", std::to_string(kDeviceId).c_str()},
        {"ge.graphRunMode", "1"},
    };
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed" << std::endl;
        return kFailed;
    }

    const int ret = RunExample();
    ge::GEFinalize();
    return ret;
}
