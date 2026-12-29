/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// test_geir for ForeachMinimumScalar (GEIR graph-mode verify, dynamic tensor-list input + static scalar).
#include <iostream>
#include <vector>
#include <string>
#include <map>
#include <new>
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
#include "../op_graph/foreach_minimum_scalar_proto.h"

using namespace ge;
using std::map;
using std::string;
using std::vector;

static string GetTime()
{
    time_t t;
    time(&t);
    char b[64];
    strftime(b, sizeof(b), "%Y-%m-%d %H:%M:%S,000", localtime(&t));
    return b;
}

static int32_t MkF32(const string& name, int idx, const vector<int64_t>& shape, vector<Tensor>& input, float value,
                     Operator& data)
{
    auto d = op::Data(name.c_str()).set_attr_index(idx);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    size_t n = 1;
    for (auto s : shape) {
        n *= s;
    }
    if (n == 0) {
        return FAILED;
    }
    float* p = new (std::nothrow) float[n];
    if (p == nullptr) {
        return FAILED;
    }
    for (size_t i = 0; i < n; ++i) {
        p[i] = value;
    }
    Tensor tensor(desc, reinterpret_cast<uint8_t*>(p), n * sizeof(float));
    input.push_back(tensor);
    delete[] p;
    d.update_input_desc_x(desc);
    d.update_output_desc_y(desc);
    data = d;
    return SUCCESS;
}

int CreateOppInGraph(vector<Tensor>& input, vector<Operator>& inputs, vector<Operator>& outputs, Graph& graph)
{
    const int N = 2; // 2 tensors per list
    vector<int64_t> tShape = {4};
    int idx = 0;
    // 用 NamedIoNodeBuilder 按 IR 定义顺序（x, scalar）构建节点，
    // 避免旧 Operator 序列化按端口名排序导致静态输入前置、动态实例表错位
    vector<GNode> dataNodes;
    auto addData = [&](const string& name, const vector<int64_t>& shape, float value) -> int32_t {
        Operator d;
        if (MkF32(name, idx++, shape, input, value, d) != SUCCESS) {
            printf("Generate data %s failed\n", name.c_str());
            return FAILED;
        }
        dataNodes.push_back(graph.AddNodeByOp(d));
        inputs.push_back(d);
        return SUCCESS;
    };
    NamedIoNodeBuilder builder(graph);
    builder.Type("ForeachMinimumScalar").Name("foreachMinimumScalar1");
    TensorDesc xd(ge::Shape(tShape), FORMAT_ND, DT_FLOAT);
    TensorDesc sd(ge::Shape({1}), FORMAT_ND, DT_FLOAT);
    // IR 顺序为动态输入 x 在前、静态输入 scalar 在后，构图顺序需与之一致
    int port = 0;
    for (int i = 0; i < N; ++i) {
        if (addData("x_" + std::to_string(i), tShape, 2.0f) != SUCCESS) {
            return FAILED;
        }
        builder.AddInput(("x" + std::to_string(i)).c_str(), xd);
        port++;
    }
    if (addData("scalar", {1}, 1.0f) != SUCCESS) {
        return FAILED;
    }
    builder.AddInput("scalar", sd);
    port++;
    for (int i = 0; i < N; ++i) {
        builder.AddOutput(("y" + std::to_string(i)).c_str(), xd);
    }
    AscendString errMsg;
    auto opNode = builder.Build(errMsg);
    if (opNode == nullptr) {
        printf("NamedIoNodeBuilder Build failed: %s\n", errMsg.GetString());
        return FAILED;
    }
    for (int k = 0; k < port; ++k) {
        if (graph.AddDataEdge(dataNodes[k], 0, *opNode, k) != GRAPH_SUCCESS) {
            printf("AddDataEdge failed at port %d\n", k);
            return FAILED;
        }
    }
    vector<std::pair<GNode, int32_t>> outPorts;
    for (int i = 0; i < N; ++i) {
        outPorts.push_back({*opNode, i});
    }
    if (graph.SetOutputs(outPorts) != GRAPH_SUCCESS) {
        printf("SetOutputs failed\n");
        return FAILED;
    }
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    Graph graph("tc_ge_irrun_test");
    vector<ge::Tensor> input;
    map<AscendString, AscendString> go = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(go) != SUCCESS) {
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());
    vector<Operator> inputs{}, outputs{};
    if (CreateOppInGraph(input, inputs, outputs, graph) != SUCCESS) {
        GEFinalize();
        return FAILED;
    }
    if (!inputs.empty())
        graph.SetInputs(inputs); // outputs 已在 CreateOppInGraph 内经 GNode 端口设置
    map<AscendString, AscendString> opts = {};
    Session* session = new Session(opts);
    if (session == nullptr) {
        GEFinalize();
        return FAILED;
    }
    uint32_t gid = 0;
    if (session->AddGraph(gid, graph, opts) != SUCCESS) {
        printf("%s - ERROR - [XIR]: AddGraph failed\n", GetTime().c_str());
        delete session;
        GEFinalize();
        return FAILED;
    }
    vector<ge::Tensor> output;
    if (session->RunGraph(gid, input, output) != SUCCESS) {
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success, output num %zu\n", GetTime().c_str(),
           output.size());
    if (!output.empty() && output[0].GetData() != nullptr) {
        printf("%s - INFO - [XIR]: y[0][0] = %f (expect min(2.0, 1.0) = 1.0)\n", GetTime().c_str(),
               reinterpret_cast<const float*>(output[0].GetData())[0]);
    }
    delete session;
    ge::GEFinalize();
    return SUCCESS;
}
