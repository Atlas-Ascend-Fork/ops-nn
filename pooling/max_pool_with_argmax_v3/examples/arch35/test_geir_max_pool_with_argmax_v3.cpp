/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Ascend950PR/Ascend950DT (arch35) GEIR graph-mode example.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <new>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "graph/operator.h"
#include "graph/operator_reg.h"
#include "tensor.h"
#include "types.h"
#include "../../op_graph/max_pool_with_argmax_v3_proto.h"

#define FAILED -1
#define SUCCESS 0

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
} // namespace ge

using namespace ge;
using std::string;
using std::vector;

typedef struct {
    ge::TensorDesc desc;
    size_t bufferSize;
    uint8_t* data;
} AllocatedTensor;

static AllocatedTensor CreateTensorFromFloat(const vector<int64_t>& shape, const vector<float>& hostData)
{
    AllocatedTensor result;
    result.desc = ge::TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    result.desc.SetPlacement(ge::kPlacementHost);
    result.desc.SetFormat(FORMAT_ND);
    result.desc.SetRealDimCnt(shape.size());
    result.bufferSize = hostData.size() * sizeof(float);
    result.data = new (std::nothrow) uint8_t[result.bufferSize];
    if (result.data != nullptr) {
        std::memcpy(result.data, hostData.data(), result.bufferSize);
    }
    return result;
}

static bool InitEnv()
{
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        printf("Initialize ge failed, ret=%u\n", static_cast<uint32_t>(ret));
        return false;
    }
    return true;
}

static bool AddGraphToSession(ge::Session& session, ge::Graph& graph, uint32_t graphId)
{
    std::map<AscendString, AscendString> graphOptions;
    Status ret = session.AddGraph(graphId, graph, graphOptions);
    if (ret != SUCCESS) {
        printf("Add graph to session failed, ret=%u\n", static_cast<uint32_t>(ret));
        return false;
    }
    return true;
}

static bool RunGraph(ge::Session& session, uint32_t graphId, std::vector<ge::Tensor>& input,
                     std::vector<ge::Tensor>& output)
{
    Status ret = session.RunGraph(graphId, input, output);
    if (ret != SUCCESS) {
        printf("Run graph failed, ret=%u\n", static_cast<uint32_t>(ret));
        return false;
    }
    return true;
}

static bool CreateAndConfigGraph(ge::Graph& graph, std::vector<ge::Tensor>& input)
{
    vector<int64_t> xShape = {1, 1, 4, 3};
    vector<int64_t> yShape = {1, 1, 2, 1};
    vector<int64_t> argmaxShape = {1, 1, 2, 1};
    vector<float> xData = {0.0850F, -0.5147F, -0.0212F, -0.5654F, -0.3222F, 0.5847F,
                           1.7510F, 0.9954F,  0.1842F,  0.8392F,  0.4835F,  0.9213F};

    AllocatedTensor xTensor = CreateTensorFromFloat(xShape, xData);
    if (xTensor.data == nullptr) {
        return false;
    }

    auto data = op::Data("placeholder_x").set_attr_index(0);
    data.update_input_desc_x(xTensor.desc);
    data.update_output_desc_y(xTensor.desc);
    graph.AddOp(data);

    auto add1 = op::MaxPoolWithArgmaxV3("max_pool_with_argmax_v3");
    add1.set_input_x(data);
    add1.set_attr_ksize(vector<int64_t>{2, 2});
    add1.set_attr_strides(vector<int64_t>{2, 2});
    add1.set_attr_pads(vector<int64_t>{0, 0});
    add1.set_attr_dtype(3);
    add1.set_attr_dilation(vector<int64_t>{1, 1});
    add1.set_attr_ceil_mode(false);
    add1.set_attr_data_format("NCHW");
    add1.update_output_desc_y(ge::TensorDesc(ge::Shape(yShape), FORMAT_ND, DT_FLOAT));
    add1.update_output_desc_argmax(ge::TensorDesc(ge::Shape(argmaxShape), FORMAT_ND, DT_INT32));

    graph.SetInputs({data}).SetOutputs({add1});

    ge::Tensor inputTensor(xTensor.desc, xTensor.data, xTensor.bufferSize);
    delete[] xTensor.data;
    input.push_back(inputTensor);
    return true;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;

    ge::Graph graph("max_pool_with_argmax_v3_graph");
    std::vector<ge::Tensor> input;
    std::vector<ge::Tensor> output;

    if (!InitEnv()) {
        return FAILED;
    }
    if (!CreateAndConfigGraph(graph, input)) {
        ge::GEFinalize();
        return FAILED;
    }

    bool runSuccess = true;
    {
        std::map<AscendString, AscendString> sessionOptions;
        ge::Session session(sessionOptions);
        if (!AddGraphToSession(session, graph, 0)) {
            runSuccess = false;
        } else if (!RunGraph(session, 0, input, output)) {
            runSuccess = false;
        }
    }
    if (!runSuccess) {
        ge::GEFinalize();
        return FAILED;
    }

    if (output.size() < 2) {
        printf("Unexpected output tensor count: %zu\n", output.size());
        ge::GEFinalize();
        return FAILED;
    }

    const ge::TensorDesc yDesc = output[0].GetTensorDesc();
    const int64_t ySize = yDesc.GetShape().GetShapeSize();
    const uint8_t* yRaw = output[0].GetData();
    const size_t yBytes = (ySize > 0) ? static_cast<size_t>(ySize) * sizeof(float) : 0;
    if ((yBytes > 0 && yRaw == nullptr) || output[0].GetSize() < yBytes) {
        printf("Unexpected y output data, size=%zu, expect=%zu\n", output[0].GetSize(), yBytes);
        ge::GEFinalize();
        return FAILED;
    }
    const float* yData = reinterpret_cast<const float*>(yRaw);
    for (int64_t i = 0; i < ySize; ++i) {
        printf("y[%ld] = %f\n", i, yData[i]);
    }

    const ge::TensorDesc argmaxDesc = output[1].GetTensorDesc();
    const int64_t argmaxSize = argmaxDesc.GetShape().GetShapeSize();
    const uint8_t* argmaxRaw = output[1].GetData();
    const size_t argmaxBytes = (argmaxSize > 0) ? static_cast<size_t>(argmaxSize) * sizeof(int32_t) : 0;
    if ((argmaxBytes > 0 && argmaxRaw == nullptr) || output[1].GetSize() < argmaxBytes) {
        printf("Unexpected argmax output data, size=%zu, expect=%zu\n", output[1].GetSize(), argmaxBytes);
        ge::GEFinalize();
        return FAILED;
    }
    const int32_t* argmaxData = reinterpret_cast<const int32_t*>(argmaxRaw);
    for (int64_t i = 0; i < argmaxSize; ++i) {
        printf("argmax[%ld] = %d\n", i, argmaxData[i]);
    }

    static constexpr float expectedY[] = {0.0850F, 1.7510F};
    static constexpr int32_t expectedArgmax[] = {0, 6};
    bool resultOk = (ySize == 2 && argmaxSize == 2);
    for (int64_t i = 0; resultOk && i < ySize; ++i) {
        if (std::fabs(yData[i] - expectedY[i]) > 1e-5F) {
            printf("Unexpected y[%ld]: got %f, expect %f\n", i, yData[i], expectedY[i]);
            resultOk = false;
        }
    }
    for (int64_t i = 0; resultOk && i < argmaxSize; ++i) {
        if (argmaxData[i] != expectedArgmax[i]) {
            printf("Unexpected argmax[%ld]: got %d, expect %d\n", i, argmaxData[i], expectedArgmax[i]);
            resultOk = false;
        }
    }
    if (!resultOk) {
        ge::GEFinalize();
        return FAILED;
    }

    if (ge::GEFinalize() != SUCCESS) {
        return FAILED;
    }
    return SUCCESS;
}
