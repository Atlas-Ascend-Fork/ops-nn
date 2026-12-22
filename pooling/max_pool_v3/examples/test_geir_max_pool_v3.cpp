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
 * \file test_geir_max_pool_v3.cpp
 * \brief MaxPoolV3 GE graph example for Ascend 950PR/950DT.
 */
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <vector>

#include "ge/ge_api.h"
#include "ops_proto_math.h"
#include "../op_graph/max_pool_v3_proto.h"

namespace {
bool RunMaxPool()
{
    const std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    ge::Graph graph("max_pool_v3");
    ge::TensorDesc xDesc(ge::Shape({1, 1, 4, 4}), ge::FORMAT_ND, ge::DT_FLOAT);
    xDesc.SetPlacement(ge::kPlacementHost);
    ge::op::Data x("x");
    x.set_attr_index(0);
    x.update_input_desc_x(xDesc);
    x.update_output_desc_y(xDesc);

    const std::vector<int64_t> outputShape = {1, 1, 2, 2};
    ge::op::MaxPoolV3 pool("pool");
    pool.set_input_x(x)
        .set_attr_ksize({1, 1, 2, 2})
        .set_attr_strides({1, 1, 2, 2})
        .set_attr_data_format("NCHW")
        .set_attr_padding_mode("VALID");
    pool.update_output_desc_y(ge::TensorDesc(ge::Shape(outputShape), ge::FORMAT_ND, ge::DT_FLOAT));
    graph.SetInputs({x}).SetOutputs({pool});

    constexpr uint32_t graphId = 0;
    auto status = session.AddGraph(graphId, graph, options);
    if (status != ge::SUCCESS) {
        std::cerr << "AddGraph failed: " << status << std::endl;
        return false;
    }

    const float values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    ge::Tensor input(xDesc, reinterpret_cast<const uint8_t*>(values), sizeof(values));
    std::vector<ge::Tensor> outputs;
    status = session.RunGraph(graphId, {input}, outputs);
    if (status != ge::SUCCESS) {
        std::cerr << "RunGraph failed: " << status << std::endl;
        return false;
    }

    const float expected[] = {6, 8, 14, 16};
    if (outputs.size() != 1 || outputs[0].GetTensorDesc().GetShape().GetDims() != outputShape ||
        outputs[0].GetTensorDesc().GetDataType() != ge::DT_FLOAT || outputs[0].GetSize() < sizeof(expected) ||
        outputs[0].GetData() == nullptr || std::memcmp(outputs[0].GetData(), expected, sizeof(expected)) != 0) {
        std::cerr << "Unexpected MaxPoolV3 output" << std::endl;
        return false;
    }
    std::cout << "MaxPoolV3 passed: 6 8 14 16" << std::endl;
    return true;
}
} // namespace

int main()
{
    const std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "0"}, {"ge.exec.precision_mode", "must_keep_origin_dtype"}};
    auto status = ge::GEInitialize(options);
    if (status != ge::SUCCESS) {
        std::cerr << "GEInitialize failed: " << status << std::endl;
        return 1;
    }
    const bool passed = RunMaxPool();
    status = ge::GEFinalize();
    return passed && status == ge::SUCCESS ? 0 : 1;
}
