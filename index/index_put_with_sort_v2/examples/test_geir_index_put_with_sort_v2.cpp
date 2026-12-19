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
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "graph/error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "graph/operator.h"
#include "graph/operator_reg.h"
#include "securec.h"
#include "tensor.h"
#include "types.h"

namespace ge {
REG_OP(Data)
    .INPUT(x, TensorType::ALL())
    .OUTPUT(y, TensorType::ALL())
    .ATTR(index, Int, 0)
    .OP_END_FACTORY_REG(Data) REG_OP(IndexPutWithSortV2)
    .INPUT(self, TensorType::ALL())
    .INPUT(linear_index, TensorType::ALL())
    .INPUT(pos_idx, TensorType::ALL())
    .INPUT(values, TensorType::ALL())
    .OUTPUT(self, TensorType::ALL())
    .REQUIRED_ATTR(indexed_sizes, ListInt)
    .ATTR(accumulate, Bool, false)
    .OP_END_FACTORY_REG(IndexPutWithSortV2)
} // namespace ge

namespace {
constexpr int32_t RESULT_SUCCESS = 0;
constexpr int32_t RESULT_FAILED = 1;
constexpr float EXPECTED_TOLERANCE = 1e-6F;
const std::vector<int64_t> SELF_SHAPE = {2, 2};
const std::vector<int64_t> REPLACEMENT_INDEX_SHAPE = {2};
const std::vector<int64_t> ACCUMULATE_INDEX_SHAPE = {3};
const std::vector<int64_t> REPLACEMENT_VALUES_SHAPE = {2, 2};
const std::vector<int64_t> ACCUMULATE_VALUES_SHAPE = {3, 2};

bool CheckGraphStatus(ge::graphStatus status, const char* apiName, const std::string& parameterName)
{
    if (status == ge::GRAPH_SUCCESS) {
        return true;
    }
    std::printf("%s failed for %s: status=%d\n", apiName, parameterName.c_str(), static_cast<int32_t>(status));
    return false;
}

template <typename T>
bool AddInput(const std::string& name, const std::vector<int64_t>& shape, ge::DataType dataType,
              const std::vector<T>& hostData, ge::Graph& graph, ge::Operator& data,
              std::vector<ge::Operator>& graphInputs, std::vector<ge::Tensor>& runInputs)
{
    const int64_t elementCount = ge::Shape(shape).GetShapeSize();
    if (elementCount < 0 || static_cast<size_t>(elementCount) != hostData.size()) {
        std::printf("Input %s element count mismatch: actual=%zu, expected=%ld\n", name.c_str(), hostData.size(),
                    elementCount);
        return false;
    }

    ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, dataType);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetOriginFormat(ge::FORMAT_ND);
    desc.SetOriginShape(ge::Shape(shape));
    desc.SetRealDimCnt(shape.size());

    ge::Tensor tensor;
    if (!CheckGraphStatus(tensor.SetTensorDesc(desc), "Tensor::SetTensorDesc", name)) {
        return false;
    }
    const void* hostDataAddr = static_cast<const void*>(hostData.data());
    const uint8_t* inputBytes = static_cast<const uint8_t*>(hostDataAddr);
    if (!CheckGraphStatus(tensor.SetData(inputBytes, hostData.size() * sizeof(T)), "Tensor::SetData", name)) {
        return false;
    }
    if (!CheckGraphStatus(data.UpdateInputDesc("x", desc), "Operator::UpdateInputDesc", name)) {
        return false;
    }
    if (!CheckGraphStatus(data.UpdateOutputDesc("y", desc), "Operator::UpdateOutputDesc", name)) {
        return false;
    }
    if (!CheckGraphStatus(graph.AddOp(data), "Graph::AddOp", name)) {
        return false;
    }
    graphInputs.push_back(data);
    runInputs.push_back(tensor);
    return true;
}

bool BuildGraph(bool accumulate, ge::Graph& graph, std::vector<ge::Operator>& graphInputs,
                std::vector<ge::Tensor>& runInputs)
{
    const std::vector<int64_t>& indexShape = accumulate ? ACCUMULATE_INDEX_SHAPE : REPLACEMENT_INDEX_SHAPE;
    const std::vector<int64_t>& valuesShape = accumulate ? ACCUMULATE_VALUES_SHAPE : REPLACEMENT_VALUES_SHAPE;
    const std::vector<int32_t> linearIndexData = accumulate ? std::vector<int32_t>{0, 0, 2} :
                                                              std::vector<int32_t>{0, 2};
    const std::vector<int32_t> posIdxData = accumulate ? std::vector<int32_t>{2, 0, 1} : std::vector<int32_t>{1, 0};
    const std::vector<float> selfData = accumulate ? std::vector<float>{0.0F, 0.0F, 0.0F, 0.0F} :
                                                     std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F};
    const std::vector<float> valuesData = accumulate ? std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F} :
                                                       std::vector<float>{10.0F, 11.0F, 20.0F, 21.0F};

    auto self = ge::op::Data("self").set_attr_index(0);
    auto linearIndex = ge::op::Data("linear_index").set_attr_index(1);
    auto posIdx = ge::op::Data("pos_idx").set_attr_index(2);
    auto values = ge::op::Data("values").set_attr_index(3);

    // linear_index contains flattened self offsets in non-decreasing order; duplicates are consecutive.
    // pos_idx maps each sorted entry back to its original row in values. The nonzero replacement self
    // distinguishes replacement from accidental accumulation.
    if (!AddInput("self", SELF_SHAPE, ge::DT_FLOAT, selfData, graph, self, graphInputs, runInputs) ||
        !AddInput("linear_index", indexShape, ge::DT_INT32, linearIndexData, graph, linearIndex, graphInputs,
                  runInputs) ||
        !AddInput("pos_idx", indexShape, ge::DT_INT32, posIdxData, graph, posIdx, graphInputs, runInputs) ||
        !AddInput("values", valuesShape, ge::DT_FLOAT, valuesData, graph, values, graphInputs, runInputs)) {
        return false;
    }

    // Build the graph with REG_OP-compatible Data nodes and the IndexPutWithSortV2 operator.
    auto indexPut = ge::op::IndexPutWithSortV2("index_put_with_sort_v2");
    indexPut.set_input_self(self)
        .set_input_linear_index(linearIndex)
        .set_input_pos_idx(posIdx)
        .set_input_values(values)
        .set_attr_indexed_sizes({1, 0});
    if (accumulate) {
        indexPut.set_attr_accumulate(true);
    }
    // The replacement case intentionally omits accumulate to exercise its default value of false.

    ge::TensorDesc outputDesc(ge::Shape(SELF_SHAPE), ge::FORMAT_ND, ge::DT_FLOAT);
    outputDesc.SetOriginFormat(ge::FORMAT_ND);
    outputDesc.SetOriginShape(ge::Shape(SELF_SHAPE));
    if (!CheckGraphStatus(indexPut.update_output_desc_self(outputDesc), "update_output_desc_self",
                          "IndexPutWithSortV2 output self")) {
        return false;
    }
    if (!CheckGraphStatus(graph.AddOp(indexPut), "Graph::AddOp", "IndexPutWithSortV2")) {
        return false;
    }
    graph.SetInputs(graphInputs).SetOutputs({indexPut});
    return true;
}

bool CheckOutput(const std::vector<ge::Tensor>& outputs, bool accumulate)
{
    // Replacement: rows 1 and 0 of values. Accumulation: values rows 2+0 for offset 0, then row 1 for offset 2.
    const std::vector<float> expected = accumulate ? std::vector<float>{6.0F, 8.0F, 3.0F, 4.0F} :
                                                     std::vector<float>{20.0F, 21.0F, 10.0F, 11.0F};
    const char* caseName = accumulate ? "accumulate=true duplicate-index" : "default replacement";
    std::printf("[%s] RunGraph returned %zu output tensor(s)\n", caseName, outputs.size());
    if (!outputs.empty()) {
        const auto& desc = outputs[0].GetTensorDesc();
        std::printf("[%s] output[0]: dtype=%d, bytes=%zu, rank=%zu, data=%p\n", caseName, desc.GetDataType(),
                    outputs[0].GetSize(), desc.GetShape().GetDimNum(), static_cast<const void*>(outputs[0].GetData()));
        for (size_t i = 0; i < desc.GetShape().GetDimNum(); ++i) {
            std::printf("[%s] output[0].shape[%zu] = %ld\n", caseName, i, desc.GetShape().GetDim(i));
        }
    }
    if (outputs.size() != 1 || outputs[0].GetTensorDesc().GetShape().GetDims() != SELF_SHAPE ||
        outputs[0].GetTensorDesc().GetDataType() != ge::DT_FLOAT ||
        outputs[0].GetSize() != expected.size() * sizeof(float) || outputs[0].GetData() == nullptr) {
        std::printf("[%s] Output metadata verification failed\n", caseName);
        return false;
    }

    for (size_t i = 0; i < expected.size(); ++i) {
        float actual = 0.0F;
        const errno_t copyStatus = memcpy_s(&actual, sizeof(actual), outputs[0].GetData() + i * sizeof(float),
                                            sizeof(float));
        if (copyStatus != EOK) {
            std::printf("[%s] memcpy_s failed for output[0] element %zu: status=%d\n", caseName, i,
                        static_cast<int32_t>(copyStatus));
            return false;
        }
        std::printf("[%s] output[%zu] = %.1f, expected = %.1f\n", caseName, i, actual, expected[i]);
        if (!std::isfinite(actual) || std::fabs(actual - expected[i]) > EXPECTED_TOLERANCE) {
            return false;
        }
    }
    return true;
}

bool RunExample(bool accumulate)
{
    const char* caseName = accumulate ? "accumulate=true duplicate-index" : "default replacement";
    ge::Graph graph(accumulate ? "index_put_with_sort_v2_950_accumulate" : "index_put_with_sort_v2_950_replace");
    std::vector<ge::Operator> graphInputs;
    std::vector<ge::Tensor> runInputs;
    std::vector<ge::Tensor> outputs;
    bool passed = false;

    if (!BuildGraph(accumulate, graph, graphInputs, runInputs)) {
        std::printf("[%s] BuildGraph failed\n", caseName);
    } else {
        // AddGraph compiles the graph before RunGraph executes it on Ascend 950.
        std::map<ge::AscendString, ge::AscendString> sessionOptions;
        ge::Session session(sessionOptions);
        std::map<ge::AscendString, ge::AscendString> graphOptions;
        constexpr uint32_t graphId = 0;
        const ge::Status addGraphStatus = session.AddGraph(graphId, graph, graphOptions);
        if (addGraphStatus != ge::SUCCESS) {
            std::printf("[%s] AddGraph failed: status=%u\n", caseName, static_cast<uint32_t>(addGraphStatus));
        } else {
            const ge::Status runGraphStatus = session.RunGraph(graphId, runInputs, outputs);
            if (runGraphStatus != ge::SUCCESS) {
                std::printf("[%s] RunGraph failed: status=%u\n", caseName, static_cast<uint32_t>(runGraphStatus));
            } else if (!CheckOutput(outputs, accumulate)) {
                std::printf("[%s] Output verification failed\n", caseName);
            } else {
                std::printf("IndexPutWithSortV2 GEIR %s passed on Ascend 950\n", caseName);
                passed = true;
            }
        }
    }
    // The session is destroyed here, before the next case and before GEFinalize.
    return passed;
}
} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    const ge::Status initStatus = ge::GEInitialize(globalOptions);
    if (initStatus != ge::SUCCESS) {
        std::printf("GEInitialize failed: status=%u\n", static_cast<uint32_t>(initStatus));
        return RESULT_FAILED;
    }

    const bool passed = RunExample(false) && RunExample(true);
    const ge::Status finalizeStatus = ge::GEFinalize();
    if (finalizeStatus != ge::SUCCESS) {
        std::printf("GEFinalize failed: status=%u\n", static_cast<uint32_t>(finalizeStatus));
        return RESULT_FAILED;
    }
    return passed ? RESULT_SUCCESS : RESULT_FAILED;
}
