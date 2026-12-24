/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// test_geir for ForeachLerpList (GEIR graph-mode example).
// Target: Ascend950PR / Ascend950DT (SOC_VERSION: Ascend950PR).
#include <cstdio>
#include <vector>
#include <string>
#include <map>
#include <new>
#include <memory>
#include <ctime>
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "ge_ir_build.h"
#include "array_ops.h"
#include "gnode.h"
#include "named_io_node_builder.h"
#include "../op_graph/foreach_lerp_list_proto.h"
#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

static string GetTime()
{
    time_t currentTime = 0;
    if (time(&currentTime) == static_cast<time_t>(-1)) {
        return "1970-01-01 00:00:00,000";
    }
    constexpr size_t timeBufferSize = 64;
    char timeBuffer[timeBufferSize] = {0};
    struct tm* localTime = localtime(&currentTime);
    if (localTime == nullptr || strftime(timeBuffer, sizeof(timeBuffer), "%Y-%m-%d %H:%M:%S,000", localTime) == 0) {
        return "1970-01-01 00:00:00,000";
    }
    return timeBuffer;
}

static Operator MkData(const string& name, int idx, const vector<int64_t>& shape, DataType dtype, vector<Tensor>& input,
                       double fill, bool& ok)
{
    auto dataOp = op::Data(name.c_str()).set_attr_index(idx);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dtype);
    size_t elementCount = 1;
    for (auto dimSize : shape) {
        elementCount *= static_cast<size_t>(dimSize);
    }
    if (dtype == DT_FLOAT) {
        std::vector<float> values(elementCount, static_cast<float>(fill));
        Tensor tensor(desc, static_cast<const uint8_t*>(static_cast<const void*>(values.data())),
                      values.size() * sizeof(float));
        input.push_back(tensor);
    } else if (dtype == DT_INT32) {
        std::vector<int32_t> values(elementCount, static_cast<int32_t>(fill));
        Tensor tensor(desc, static_cast<const uint8_t*>(static_cast<const void*>(values.data())),
                      values.size() * sizeof(int32_t));
        input.push_back(tensor);
    } else if (dtype == DT_INT64) {
        std::vector<int64_t> values(elementCount, static_cast<int64_t>(fill));
        Tensor tensor(desc, static_cast<const uint8_t*>(static_cast<const void*>(values.data())),
                      values.size() * sizeof(int64_t));
        input.push_back(tensor);
    }
    ok = (dataOp.update_input_desc_x(desc) == GRAPH_SUCCESS && dataOp.update_output_desc_y(desc) == GRAPH_SUCCESS);
    if (!ok) {
        printf("%s - ERROR - [XIR]: update input/output desc failed\n", GetTime().c_str());
    }
    return dataOp;
}

int CreateOppInGraph(vector<Tensor>& input, vector<Operator>& inputs, Graph& graph)
{
    vector<GNode> dataNodes;
    auto addData = [&](const string& name, const vector<int64_t>& shape, DataType dtype, double fill) -> bool {
        bool ok = false;
        auto dataOp = MkData(name, static_cast<int>(input.size()), shape, dtype, input, fill, ok);
        if (!ok) {
            return false;
        }
        dataNodes.push_back(graph.AddNodeByOp(dataOp));
        inputs.push_back(dataOp);
        return true;
    };
    constexpr int64_t tensorDim = 4;
    constexpr double x1Fill = 1.0;
    constexpr double x2Fill = 2.0;
    constexpr double weightFill = 0.5;
    NamedIoNodeBuilder builder(graph);
    builder.Type("ForeachLerpList").Name("foreach_lerp_list1");
    if (!addData("x1_0", {tensorDim}, DT_FLOAT, x1Fill)) {
        return FAILED;
    }
    builder.AddInput("x10", TensorDesc(ge::Shape({tensorDim}), FORMAT_ND, DT_FLOAT));
    if (!addData("x1_1", {tensorDim}, DT_FLOAT, x1Fill)) {
        return FAILED;
    }
    builder.AddInput("x11", TensorDesc(ge::Shape({tensorDim}), FORMAT_ND, DT_FLOAT));
    if (!addData("x2_0", {tensorDim}, DT_FLOAT, x2Fill)) {
        return FAILED;
    }
    builder.AddInput("x20", TensorDesc(ge::Shape({tensorDim}), FORMAT_ND, DT_FLOAT));
    if (!addData("x2_1", {tensorDim}, DT_FLOAT, x2Fill)) {
        return FAILED;
    }
    builder.AddInput("x21", TensorDesc(ge::Shape({tensorDim}), FORMAT_ND, DT_FLOAT));
    if (!addData("weight_0", {tensorDim}, DT_FLOAT, weightFill)) {
        return FAILED;
    }
    builder.AddInput("weight0", TensorDesc(ge::Shape({tensorDim}), FORMAT_ND, DT_FLOAT));
    if (!addData("weight_1", {tensorDim}, DT_FLOAT, weightFill)) {
        return FAILED;
    }
    builder.AddInput("weight1", TensorDesc(ge::Shape({tensorDim}), FORMAT_ND, DT_FLOAT));
    builder.AddOutput("y0", TensorDesc(ge::Shape({tensorDim}), FORMAT_ND, DT_FLOAT));
    builder.AddOutput("y1", TensorDesc(ge::Shape({tensorDim}), FORMAT_ND, DT_FLOAT));
    AscendString errMsg;
    auto opNode = builder.Build(errMsg);
    if (opNode == nullptr) {
        printf("%s - ERROR - [XIR]: NamedIoNodeBuilder Build failed: %s\n", GetTime().c_str(), errMsg.GetString());
        return FAILED;
    }
    for (size_t portIndex = 0; portIndex < dataNodes.size(); ++portIndex) {
        if (graph.AddDataEdge(dataNodes[portIndex], 0, *opNode, static_cast<int32_t>(portIndex)) != GRAPH_SUCCESS) {
            printf("%s - ERROR - [XIR]: AddDataEdge failed at port %zu\n", GetTime().c_str(), portIndex);
            return FAILED;
        }
    }
    vector<std::pair<GNode, int32_t>> outPorts;
    outPorts.push_back({*opNode, 0});
    outPorts.push_back({*opNode, 1});
    if (graph.SetOutputs(outPorts) != GRAPH_SUCCESS) {
        printf("%s - ERROR - [XIR]: SetOutputs failed\n", GetTime().c_str());
        return FAILED;
    }
    return SUCCESS;
}

int main()
{
    Graph graph("tc_ge_irrun_test");
    vector<ge::Tensor> input;
    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != SUCCESS) {
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());
    struct GeFinalizeGuard {
        ~GeFinalizeGuard()
        {
            if (ge::GEFinalize() != SUCCESS) {
                printf("%s - ERROR - [XIR]: GEFinalize failed\n", GetTime().c_str());
            }
        }
    } finalizeGuard;
    vector<Operator> inputs;
    if (CreateOppInGraph(input, inputs, graph) != SUCCESS) {
        return FAILED;
    }
    if (!inputs.empty()) {
        graph.SetInputs(inputs);
    }
    map<AscendString, AscendString> sessionOptions = {};
    std::unique_ptr<Session> session(new (std::nothrow) Session(sessionOptions));
    if (session == nullptr) {
        return FAILED;
    }
    uint32_t graphId = 0;
    if (session->AddGraph(graphId, graph, sessionOptions) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Session AddGraph failed\n", GetTime().c_str());
        return FAILED;
    }
    vector<ge::Tensor> output;
    if (session->RunGraph(graphId, input, output) != SUCCESS) {
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success, output num %zu\n", GetTime().c_str(),
           output.size());
    return SUCCESS;
}
