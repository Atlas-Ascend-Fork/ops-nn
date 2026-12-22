/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Ascend950PR GEIR example for AvgPoolV2Grad.

#include <cstdint>
#include <ctime>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "../../op_graph/avg_pool_v2_grad_proto.h"
#include "tensor.h"
#include "types.h"

namespace {
constexpr int kFailed = -1;
constexpr int kSuccess = 0;
constexpr uint32_t kDeviceId = 0;

std::string GetTime()
{
    time_t now;
    time(&now);
    char buf[64] = {0};
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S,000", localtime(&now));
    return buf;
}

uint32_t GetDTypeSize(ge::DataType dt)
{
    switch (dt) {
        case ge::DT_BOOL:
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1U;
        case ge::DT_FLOAT16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2U;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4U;
        case ge::DT_DOUBLE:
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return 8U;
        default:
            return 0U;
    }
}

int WriteDataToFile(const std::string& file, uint64_t size, const uint8_t* data)
{
    std::ofstream ofs(file, std::ios::binary);
    if (!ofs.is_open()) {
        return kFailed;
    }
    ofs.write(reinterpret_cast<const char*>(data), size);
    return kSuccess;
}

void ProcessOutputData(const std::vector<ge::Tensor>& output, const std::string& tag)
{
    for (size_t i = 0; i < output.size(); i++) {
        std::string outputFile = "./tc_ge_irrun_test_avg_pool_v2_grad_" + tag + "output_" + std::to_string(i) + ".bin";
        const uint8_t* data = output[i].GetData();
        int64_t shapeSize = output[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t typeSize = GetDTypeSize(output[i].GetTensorDesc().GetDataType());
        if (typeSize == 0U) {
            std::cerr << "ERROR: output " << i << " has unsupported dtype" << std::endl;
            continue;
        }
        uint64_t dataSize = static_cast<uint64_t>(shapeSize) * typeSize;
        WriteDataToFile(outputFile, dataSize, data);
    }
}

int CreateOppInGraph(bool nhwc, std::vector<ge::Tensor>& input, std::vector<ge::Operator>& graphInputs,
                     std::vector<ge::Operator>& graphOutputs, ge::Graph& graph)
{
    // FLOAT32 测试: orig_input_shape 为 [1, 1, 4, 4]（NHWC 为 [1, 4, 4, 1]），
    // ksize/strides 均为 2x2，输入梯度为 1..4，非重叠窗口输出梯度均分到对应 2x2 区域。
    const ge::DataType dtype = ge::DT_FLOAT;
    const std::vector<int64_t> origShape = nhwc ? std::vector<int64_t>{1, 4, 4, 1} : std::vector<int64_t>{1, 1, 4, 4};
    const std::vector<int64_t> gradShape = nhwc ? std::vector<int64_t>{1, 2, 2, 1} : std::vector<int64_t>{1, 1, 2, 2};
    const std::vector<int64_t> outShape = origShape;
    const ge::Format format = nhwc ? ge::FORMAT_NHWC : ge::FORMAT_NCHW;
    const int64_t elemCount = 4;

    // orig_input_shape 常量输入
    const std::vector<int64_t> shapeDataShape = {4};
    uint8_t* shapeBuf = new (std::nothrow) uint8_t[shapeDataShape[0] * sizeof(int32_t)];
    if (shapeBuf == nullptr) {
        return kFailed;
    }
    int32_t* shapePtr = reinterpret_cast<int32_t*>(shapeBuf);
    for (size_t i = 0; i < origShape.size(); i++) {
        shapePtr[i] = static_cast<int32_t>(origShape[i]);
    }
    ge::TensorDesc shapeDesc(ge::Shape(shapeDataShape), ge::FORMAT_ND, ge::DT_INT32);
    shapeDesc.SetPlacement(ge::kPlacementHost);
    shapeDesc.SetRealDimCnt(shapeDataShape.size());
    ge::Tensor shapeTensor(shapeDesc, shapeBuf, shapeDataShape[0] * sizeof(int32_t));
    delete[] shapeBuf;

    auto shapePlaceholder = ge::op::Const("orig_input_shape");
    shapePlaceholder.SetAttr("value", shapeTensor);
    shapePlaceholder.update_output_desc_y(shapeDesc);
    graph.AddOp(shapePlaceholder);

    // input_grad 输入数据 1.0, 2.0, 3.0, 4.0
    uint8_t* buf = new (std::nothrow) uint8_t[elemCount * sizeof(float)];
    if (buf == nullptr) {
        return kFailed;
    }
    float* p = reinterpret_cast<float*>(buf);
    for (int64_t i = 0; i < elemCount; i++) {
        p[i] = static_cast<float>(i + 1);
    }
    ge::TensorDesc inputDesc(ge::Shape(gradShape), format, dtype);
    inputDesc.SetPlacement(ge::kPlacementHost);
    inputDesc.SetRealDimCnt(gradShape.size());
    ge::Tensor inputTensor(inputDesc, buf, elemCount * sizeof(float));
    delete[] buf;

    auto data = ge::op::Data("input_grad").set_attr_index(0);
    data.update_input_desc_x(inputDesc);
    data.update_output_desc_y(inputDesc);
    graph.AddOp(data);

    auto avgPoolV2Grad = ge::op::AvgPoolV2Grad("avg_pool_v2_grad");
    avgPoolV2Grad.set_input_orig_input_shape(shapePlaceholder);
    avgPoolV2Grad.update_input_desc_orig_input_shape(shapeDesc);
    avgPoolV2Grad.set_input_input_grad(data);
    avgPoolV2Grad.update_input_desc_input_grad(inputDesc);
    avgPoolV2Grad.set_attr_ksize(nhwc ? std::vector<int64_t>{1, 2, 2, 1} : std::vector<int64_t>{1, 1, 2, 2});
    avgPoolV2Grad.set_attr_strides(nhwc ? std::vector<int64_t>{1, 2, 2, 1} : std::vector<int64_t>{1, 1, 2, 2});
    avgPoolV2Grad.set_attr_padding_mode("CALCULATED");
    avgPoolV2Grad.set_attr_pads(std::vector<int64_t>{0, 0, 0, 0});
    avgPoolV2Grad.set_attr_data_format(nhwc ? "NHWC" : "NCHW");
    avgPoolV2Grad.set_attr_global_pooling(false);
    avgPoolV2Grad.set_attr_ceil_mode(false);
    avgPoolV2Grad.set_attr_exclusive(true);
    avgPoolV2Grad.set_attr_divisor_override(static_cast<int64_t>(0));

    ge::TensorDesc outDesc(ge::Shape(outShape), format, dtype);
    avgPoolV2Grad.update_output_desc_out_grad(outDesc);

    input.push_back(inputTensor);
    graphInputs.push_back(data);
    graphOutputs.push_back(avgPoolV2Grad);
    return kSuccess;
}

int RunGraphWithLayout(ge::Session* session, uint32_t graphId, bool nhwc, const std::string& tag)
{
    ge::Graph graph(nhwc ? "avg_pool_v2_grad_graph_nhwc" : "avg_pool_v2_grad_graph");
    std::vector<ge::Tensor> inputs;
    std::vector<ge::Operator> graphInputs;
    std::vector<ge::Operator> graphOutputs;
    if (CreateOppInGraph(nhwc, inputs, graphInputs, graphOutputs, graph) != kSuccess) {
        std::cerr << "CreateGraph failed, nhwc=" << nhwc << std::endl;
        return kFailed;
    }
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);
    if (session->AddGraph(graphId, graph) != ge::SUCCESS) {
        std::cerr << "AddGraph failed, nhwc=" << nhwc << std::endl;
        return kFailed;
    }

    std::vector<ge::Tensor> outputs;
    if (session->RunGraph(graphId, inputs, outputs) != ge::SUCCESS) {
        std::cerr << "RunGraph failed, nhwc=" << nhwc << std::endl;
        return kFailed;
    }

    ProcessOutputData(outputs, tag);
    return kSuccess;
}
} // namespace

int main()
{
    std::cout << GetTime() << " - INFO - Start AvgPoolV2Grad GEIR example" << std::endl;
    std::map<ge::AscendString, ge::AscendString> globalOptions = {
        {"ge.exec.deviceId", std::to_string(kDeviceId).c_str()},
        {"ge.graphRunMode", "1"},
    };
    if (ge::GEInitialize(globalOptions) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed" << std::endl;
        return kFailed;
    }

    // session 选项：ge.jit_compile=0 二进制复用（直接加载算子包内预编译 kernel）。
    std::map<ge::AscendString, ge::AscendString> sessionOptions = {
        {"ge.exec.deviceId", std::to_string(kDeviceId).c_str()},
        {"ge.jit_compile", "0"},
    };
    ge::Session* session = new (std::nothrow) ge::Session(sessionOptions);
    if (session == nullptr) {
        std::cerr << "Create session failed" << std::endl;
        ge::GEFinalize();
        return kFailed;
    }

    if (RunGraphWithLayout(session, 0, false, "") != kSuccess ||
        RunGraphWithLayout(session, 1, true, "nhwc_") != kSuccess) {
        delete session;
        ge::GEFinalize();
        return kFailed;
    }

    delete session;
    if (ge::GEFinalize() != ge::SUCCESS) {
        std::cerr << "GEFinalize failed" << std::endl;
        return kFailed;
    }
    std::cout << GetTime() << " - INFO - AvgPoolV2Grad GEIR example success" << std::endl;
    return kSuccess;
}
