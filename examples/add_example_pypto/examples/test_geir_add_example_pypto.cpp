/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_add_example_pypto.cpp
 * \brief AddExamplePypto算子的GE图模式调用样例：构图时直接使用算子IR定义(op_graph)，
 * 经ge::Session完成图编译并在NPU上执行，最后校验结果。
 */

#include <stdint.h>
#include <time.h>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "acl/acl_base_rt.h"
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "graph/error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "ops_proto_legacy.h"
#include "ge_ir_build.h"

#include "../op_graph/add_example_pypto_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

// 输入为FP16，shape需为2维且两个维度均为16的倍数（与op_host/add_example_pypto_tiling.cpp中的约束一致）
constexpr int64_t ROWS = 32;
constexpr int64_t COLUMNS = 64;

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

// 向图中添加一个FP16输入（Data算子），index为该输入在图输入列表中的序号。
// Tensor不接管内存，宿侧数据由hostBufs持有，需保证其在RunGraph结束前一直有效
void AddInput(int32_t index, float value, Operator& placeholder, vector<vector<aclFloat16>>& hostBufs,
              vector<Tensor>& input, vector<Operator>& inputs, Graph& graph)
{
    vector<int64_t> shape = {ROWS, COLUMNS};
    string name = "placeholder" + std::to_string(index);
    auto data = op::Data(name.c_str()).set_attr_index(index);
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT16);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);

    size_t size = ROWS * COLUMNS;
    hostBufs.emplace_back(size, aclFloatToFloat16(value));
    Tensor tensor(desc, reinterpret_cast<uint8_t*>(hostBufs.back().data()), size * sizeof(aclFloat16));

    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    graph.AddOp(data);
    placeholder = data;
    input.push_back(tensor);
    inputs.push_back(placeholder);
}

// 构造AddExamplePypto单算子图：输入x1=1、x2=2，预期输出y=3
void CreateOppInGraph(vector<vector<aclFloat16>>& hostBufs, vector<Tensor>& input, vector<Operator>& inputs,
                      vector<Operator>& outputs, Graph& graph)
{
    auto add1 = op::AddExamplePypto("add1");
    Operator placeholderX1;
    Operator placeholderX2;
    AddInput(0, 1.0F, placeholderX1, hostBufs, input, inputs, graph);
    AddInput(1, 2.0F, placeholderX2, hostBufs, input, inputs, graph);
    add1.set_input_x1(placeholderX1);
    add1.set_input_x2(placeholderX2);
    add1.update_output_desc_y(TensorDesc(ge::Shape(vector<int64_t>{ROWS, COLUMNS}), FORMAT_ND, DT_FLOAT16));
    outputs.push_back(add1);
}

// 创建Session执行图并校验结果。Session由unique_ptr持有，在函数退出时析构，早于GEFinalize
int32_t RunGraphAndCheck(const Graph& graph, const vector<Tensor>& input)
{
    printf("%s - INFO - [XIR]: Start to create ir session\n", GetTime().c_str());
    map<AscendString, AscendString> build_options;
    std::unique_ptr<ge::Session> session = std::make_unique<ge::Session>(build_options);

    uint32_t graph_id = 0;
    map<AscendString, AscendString> graph_options;
    Status ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Session add ir compute graph failed\n", GetTime().c_str());
        return FAILED;
    }

    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    vector<Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    // 校验结果：y = x1 + x2 = 1 + 2 = 3
    if (output.size() != 1 || output[0].GetData() == nullptr) {
        printf("%s - ERROR - [XIR]: Invalid output tensor\n", GetTime().c_str());
        return FAILED;
    }
    int64_t elementNum = output[0].GetTensorDesc().GetShape().GetShapeSize();
    if (elementNum <= 0) {
        printf("%s - ERROR - [XIR]: Invalid output element num %lld\n", GetTime().c_str(),
               static_cast<long long>(elementNum));
        return FAILED;
    }
    const aclFloat16* outputData = reinterpret_cast<const aclFloat16*>(output[0].GetData());
    int64_t mismatch = 0;
    for (int64_t i = 0; i < elementNum; i++) {
        if (aclFloat16ToFloat(outputData[i]) != 3.0F) {
            mismatch++;
        }
    }
    printf("%s - INFO - [XIR]: elementNum = %lld, y[0] = %f, mismatch = %lld\n", GetTime().c_str(),
           static_cast<long long>(elementNum), aclFloat16ToFloat(outputData[0]), static_cast<long long>(mismatch));
    return mismatch == 0 ? SUCCESS : FAILED;
}

int main()
{
    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }

    Graph graph("tc_ge_irrun_test");
    vector<vector<aclFloat16>> hostBufs;
    vector<Tensor> input;
    vector<Operator> inputs{};
    vector<Operator> outputs{};
    CreateOppInGraph(hostBufs, input, inputs, outputs, graph);
    graph.SetInputs(inputs).SetOutputs(outputs);

    int32_t result = RunGraphAndCheck(graph, input);
    printf("%s - INFO - [XIR]: Precision is %s\n", GetTime().c_str(), result == SUCCESS ? "ok" : "wrong");

    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return result;
}
