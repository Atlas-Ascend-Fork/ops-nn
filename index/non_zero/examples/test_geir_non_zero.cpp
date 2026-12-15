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
 * \file test_geir_non_zero.cpp
 * \brief Graph-mode (GE IR) sample for NonZero.
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <new>
#include <vector>

#include "graph/graph.h"
#include "graph/operator.h"
#include "graph/operator_reg.h"
#include "graph/tensor.h"
#include "graph/types.h"
#include "ge/ge_api.h"
#include "ge/ge_api_types.h"
#include "ge/ge_error_codes.h"

#include "../op_graph/non_zero_proto.h"

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge

namespace {

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    ge::Status ret = ge::GEInitialize(globalOptions);
    if (ret != ge::GRAPH_SUCCESS) {
        std::cerr << "GEInitialize failed, ret=" << ret << std::endl;
        return -1;
    }

    ge::Graph graph("non_zero_geir_sample");

    // 1. 构建输入占位 Data 节点
    ge::op::Data dataOp("data");
    dataOp.set_attr_index(0);
    std::vector<int64_t> selfShape = {4, 2};
    ge::TensorDesc selfDesc(ge::Shape(selfShape), ge::FORMAT_ND, ge::DT_FLOAT);
    selfDesc.SetPlacement(ge::kPlacementHost);
    (void)dataOp.update_output_desc_y(selfDesc);

    // 2. 构建 NonZero 算子节点
    ge::op::NonZero nonZero("non_zero");
    nonZero.set_input_x(dataOp);
    nonZero.set_attr_transpose(false);
    // 输出 out 为二维张量：[N, D]，N 为非零元素个数，D 为 self 的维度数
    std::vector<int64_t> outShape = {GetShapeSize(selfShape), static_cast<int64_t>(selfShape.size())};
    ge::TensorDesc outDesc(ge::Shape(outShape), ge::FORMAT_ND, ge::DT_INT64);
    (void)nonZero.update_output_desc_y(outDesc);

    (void)graph.AddOp(dataOp);
    (void)graph.AddOp(nonZero);
    std::vector<ge::Operator> graphInputs = {dataOp};
    std::vector<ge::Operator> graphOutputs = {nonZero};
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    // 3. 创建 Session 并下发图
    std::map<ge::AscendString, ge::AscendString> sessionOptions = {};
    ge::Session* session = new (std::nothrow) ge::Session(sessionOptions);
    if (session == nullptr) {
        std::cerr << "Create session failed" << std::endl;
        (void)ge::GEFinalize();
        return -1;
    }
    const uint32_t graphId = 0;
    ret = session->AddGraph(graphId, graph);
    if (ret != ge::GRAPH_SUCCESS) {
        std::cerr << "AddGraph failed, ret=" << ret << std::endl;
        delete session;
        (void)ge::GEFinalize();
        return -1;
    }

    // 4. 执行图
    std::vector<float> selfHostData = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<ge::Tensor> inputs;
    inputs.emplace_back(selfDesc, reinterpret_cast<uint8_t*>(selfHostData.data()), selfHostData.size() * sizeof(float));
    std::vector<ge::Tensor> outputs;
    ret = session->RunGraph(graphId, inputs, outputs);
    if (ret != ge::GRAPH_SUCCESS) {
        std::cerr << "RunGraph failed, ret=" << ret << std::endl;
        delete session;
        (void)ge::GEFinalize();
        return -1;
    }
    std::cout << "RunGraph success, output count=" << outputs.size() << std::endl;

    // 4.1 打印输出 out：[N, D]，每个非零元素一行坐标
    if (!outputs.empty()) {
        const ge::TensorDesc& outDesc = outputs[0].GetTensorDesc();
        int64_t outSize = outDesc.GetShape().GetShapeSize();
        std::cout << "output[0] dtype=" << outDesc.GetDataType() << ", shape_size=" << outSize << std::endl;
        const int64_t* outData = reinterpret_cast<const int64_t*>(outputs[0].GetData());
        for (int64_t i = 0; i < outSize; ++i) {
            std::cout << outData[i] << ((i + 1) % 2 == 0 ? '\n' : ' ');
        }
    }

    // 5. 释放资源：先析构 Session，再释放 GE 环境
    delete session;
    ret = ge::GEFinalize();
    return ret == ge::GRAPH_SUCCESS ? 0 : -1;
}
