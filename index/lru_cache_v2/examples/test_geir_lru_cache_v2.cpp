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
 * \file test_geir_lru_cache_v2.cpp
 * \brief GE IR graph-mode invocation example for LRUCacheV2.
 */

#include <iostream>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <vector>
#include <string>
#include <map>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/lru_cache_v2_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

namespace {
constexpr int64_t EMBEDDING_DIM = 8;
constexpr int64_t SET_NUM = 8;
constexpr int64_t WAY_NUM = 64;
constexpr int64_t TAG_NUM = SET_NUM * WAY_NUM;
constexpr int64_t CACHE_SIZE = TAG_NUM * EMBEDDING_DIM;
constexpr int64_t DATA_ROWS = 512;
constexpr int64_t INDEX_LEN = 32;
constexpr int64_t MISS_NUM = 16;

int32_t g_failedCount = 0;
// Fills the data input of the flush step: only rows the kernel writes back
// can differ from it afterwards.
constexpr float kSentinel = -1.0f;

void Check(bool cond, const string& msg)
{
    if (cond) {
        printf("[PASS] %s\n", msg.c_str());
    } else {
        g_failedCount++;
        printf("[FAIL] %s\n", msg.c_str());
    }
}

uint32_t GetDataTypeSize(DataType dt)
{
    switch (dt) {
        case DT_FLOAT:
        case DT_INT32:
        case DT_UINT32:
            return 4;
        case DT_FLOAT16:
        case DT_BF16:
        case DT_INT16:
        case DT_UINT16:
            return 2;
        case DT_INT64:
        case DT_UINT64:
        case DT_DOUBLE:
            return 8;
        case DT_INT8:
        case DT_UINT8:
        case DT_BOOL:
            return 1;
        default:
            return 4;
    }
}

int32_t GenDataTensor(const vector<int64_t>& shape, DataType dtype, const uint8_t* value, ge::Tensor& tensor)
{
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dtype);
    desc.SetRealDimCnt(shape.size());
    size_t size = 1;
    for (size_t i = 0; i < shape.size(); i++) {
        size *= static_cast<size_t>(shape[i]);
    }
    size_t dataLen = size * GetDataTypeSize(dtype);
    uint8_t* pData = new (std::nothrow) uint8_t[dataLen];
    if (pData == nullptr) {
        return FAILED;
    }
    memcpy(pData, value, dataLen);
    tensor = Tensor(desc, pData, dataLen);
    delete[] pData;
    return SUCCESS;
}

int32_t RebuildTensor(const ge::Tensor& src, ge::Tensor& tensor)
{
    TensorDesc desc = src.GetTensorDesc();
    size_t bytes = static_cast<size_t>(desc.GetShape().GetShapeSize()) * GetDataTypeSize(desc.GetDataType());
    uint8_t* pData = new (std::nothrow) uint8_t[bytes];
    if (pData == nullptr) {
        return FAILED;
    }
    memcpy(pData, src.GetData(), bytes);
    tensor = Tensor(desc, pData, bytes);
    delete[] pData;
    return SUCCESS;
}

// Same descriptor as src, every element set to sentinel: lets a check tell
// "the kernel wrote this row" apart from "the row already happened to hold
// the expected value".
int32_t SentinelTensor(const ge::Tensor& src, float sentinel, ge::Tensor& tensor)
{
    TensorDesc desc = src.GetTensorDesc();
    size_t bytes = static_cast<size_t>(desc.GetShape().GetShapeSize()) * GetDataTypeSize(desc.GetDataType());
    uint8_t* pData = new (std::nothrow) uint8_t[bytes];
    if (pData == nullptr) {
        return FAILED;
    }
    for (size_t i = 0; i < bytes / sizeof(float); i++) {
        reinterpret_cast<float*>(pData)[i] = sentinel;
    }
    tensor = Tensor(desc, pData, bytes);
    delete[] pData;
    return SUCCESS;
}

int32_t* AsI32(ge::Tensor& t) { return reinterpret_cast<int32_t*>(t.GetData()); }

float* AsF32(ge::Tensor& t) { return reinterpret_cast<float*>(t.GetData()); }

int32_t AddDataInput(Graph& graph, op::LRUCacheV2& lruOp, vector<Operator>& inputOps, vector<ge::Tensor>& inputTensors,
                     uint32_t idx, const vector<int64_t>& shape, DataType dtype, const vector<int32_t>& i32Value,
                     const vector<float>& f32Value)
{
    auto dataNode = op::Data("placeholder" + std::to_string(idx));
    dataNode.set_attr_index(idx);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    dataNode.update_input_desc_x(desc);
    dataNode.update_output_desc_y(desc);
    graph.AddOp(dataNode);
    inputOps.push_back(dataNode);
    ge::Tensor tensor;
    if (dtype == DT_FLOAT) {
        if (GenDataTensor(shape, dtype, reinterpret_cast<const uint8_t*>(f32Value.data()), tensor) != SUCCESS) {
            return FAILED;
        }
    } else {
        if (GenDataTensor(shape, dtype, reinterpret_cast<const uint8_t*>(i32Value.data()), tensor) != SUCCESS) {
            return FAILED;
        }
    }
    inputTensors.push_back(tensor);
    return SUCCESS;
}

vector<int32_t> GenIndexList()
{
    vector<int32_t> indexValue(INDEX_LEN, 0);
    for (int64_t k = 0; k < MISS_NUM; k++) {
        indexValue[2 * k] = static_cast<int32_t>((k % 8) + 8 * (k / 2));
        indexValue[2 * k + 1] = static_cast<int32_t>((k % 8) + 8 * (32 + k / 2));
    }
    return indexValue;
}

vector<int32_t> GenTagValue()
{
    vector<int32_t> tagValue(TAG_NUM, 0);
    for (int64_t s = 0; s < SET_NUM; s++) {
        for (int64_t w = 0; w < WAY_NUM; w++) {
            tagValue[s * WAY_NUM + w] = static_cast<int32_t>(s + 8 * (w % 32));
        }
    }
    return tagValue;
}

vector<float> GenCacheValue(const vector<int32_t>& tagValue)
{
    vector<float> cacheValue(CACHE_SIZE, 0.0f);
    for (int64_t slot = 0; slot < TAG_NUM; slot++) {
        float v = static_cast<float>(tagValue[slot]);
        for (int64_t j = 0; j < EMBEDDING_DIM; j++) {
            cacheValue[slot * EMBEDDING_DIM + j] = v;
        }
    }
    return cacheValue;
}

vector<float> GenDataValue()
{
    vector<float> dataValue(DATA_ROWS * EMBEDDING_DIM, 0.0f);
    for (int64_t i = 0; i < DATA_ROWS; i++) {
        float v = static_cast<float>(i);
        for (int64_t j = 0; j < EMBEDDING_DIM; j++) {
            dataValue[i * EMBEDDING_DIM + j] = v;
        }
    }
    return dataValue;
}
} // namespace

int CreateOppInGraph(vector<ge::Tensor>& input, vector<Operator>& inputOps, vector<Operator>& outputOps, Graph& graph)
{
    auto lruOp = op::LRUCacheV2("lru_cache_v2");

    TensorDesc indexDesc(ge::Shape({INDEX_LEN}), FORMAT_ND, DT_INT32);
    TensorDesc dataDesc(ge::Shape({DATA_ROWS, EMBEDDING_DIM}), FORMAT_ND, DT_FLOAT);
    TensorDesc cacheDesc(ge::Shape({CACHE_SIZE}), FORMAT_ND, DT_FLOAT);
    TensorDesc tagDesc(ge::Shape({TAG_NUM}), FORMAT_ND, DT_INT32);
    TensorDesc lastCallDesc(ge::Shape({1}), FORMAT_ND, DT_INT32);

    lruOp.update_input_desc_index_list(indexDesc);
    lruOp.update_input_desc_data(dataDesc);
    lruOp.update_input_desc_cache(cacheDesc);
    lruOp.update_input_desc_tag(tagDesc);
    lruOp.update_input_desc_is_last_call(lastCallDesc);
    lruOp.update_output_desc_data(dataDesc);
    lruOp.update_output_desc_cache(cacheDesc);
    lruOp.update_output_desc_tag(tagDesc);
    lruOp.update_output_desc_index_offset_list(indexDesc);
    lruOp.update_output_desc_not_in_cache_index_list(indexDesc);
    lruOp.update_output_desc_not_in_cache_number(lastCallDesc);
    lruOp.set_attr_pre_route_count(1);

    vector<int32_t> indexValue = GenIndexList();
    vector<int32_t> tagValue = GenTagValue();
    vector<float> cacheValue = GenCacheValue(tagValue);
    vector<float> dataValue = GenDataValue();
    vector<int32_t> lastCallValue = {0};

    // The first input whose tensor cannot be built stops the ones after it.
    const bool inputsOk = AddDataInput(graph, lruOp, inputOps, input, 0, {INDEX_LEN}, DT_INT32, indexValue, {}) ==
                              SUCCESS &&
                          AddDataInput(graph, lruOp, inputOps, input, 1, {DATA_ROWS, EMBEDDING_DIM}, DT_FLOAT, {},
                                       dataValue) == SUCCESS &&
                          AddDataInput(graph, lruOp, inputOps, input, 2, {CACHE_SIZE}, DT_FLOAT, {}, cacheValue) ==
                              SUCCESS &&
                          AddDataInput(graph, lruOp, inputOps, input, 3, {TAG_NUM}, DT_INT32, tagValue, {}) ==
                              SUCCESS &&
                          AddDataInput(graph, lruOp, inputOps, input, 4, {1}, DT_INT32, lastCallValue, {}) == SUCCESS;
    if (!inputsOk) {
        printf("Build the input tensors failed\n");
        return FAILED;
    }
    lruOp.set_input_index_list(inputOps[0]);
    lruOp.set_input_data(inputOps[1]);
    lruOp.set_input_cache(inputOps[2]);
    lruOp.set_input_tag(inputOps[3]);
    lruOp.set_input_is_last_call(inputOps[4]);

    outputOps.push_back(lruOp);
    return SUCCESS;
}

void VerifyStep(vector<ge::Tensor>& output, bool flushStep)
{
    if (output.size() != 6) {
        printf("[FAIL] output size %zu != 6\n", output.size());
        g_failedCount++;
        return;
    }
    float* dataData = AsF32(output[0]);
    float* cacheData = AsF32(output[1]);
    int32_t* tagData = AsI32(output[2]);
    int32_t* offsetData = AsI32(output[3]);
    int32_t* notInListData = AsI32(output[4]);
    int32_t* notInNumData = AsI32(output[5]);
    if (!flushStep) {
        // not_in_cache_number counts the OVERFLOW: misses a set could not take
        // beyond (way_num - cache_count). Every set here has 2 hits and 2
        // misses (bound 62), so nothing overflows.
        Check(notInNumData[0] == 0, "not_in_cache_number == 0 (no overflow)");
        bool offsetOk = true;
        for (int64_t k = 0; k < MISS_NUM; k++) {
            if (offsetData[2 * k] < 0 || offsetData[2 * k + 1] != -1) {
                offsetOk = false;
            }
        }
        Check(offsetOk, "index_offset_list: hit >= 0 and miss == -1");
        // index_offset_list holds the ELEMENT offset into the flattened cache,
        // i.e. (set_id * 64 + way_id) * EMBEDDING_DIM.
        bool hitOffsetOk = true;
        for (int64_t k = 0; k < MISS_NUM; k++) {
            int32_t hitIdx = static_cast<int32_t>((k % 8) + 8 * (k / 2));
            int32_t offset = offsetData[2 * k];
            if (offset % EMBEDDING_DIM != 0) {
                hitOffsetOk = false;
                break;
            }
            int32_t slot = offset / EMBEDDING_DIM;
            if (slot < 0 || slot >= TAG_NUM || tagData[slot] != hitIdx) {
                hitOffsetOk = false;
            }
        }
        Check(hitOffsetOk, "hit offset / EMBEDDING_DIM points to the way holding the index");
        bool missInserted = true;
        for (int64_t k = 0; k < MISS_NUM; k++) {
            int32_t missIdx = static_cast<int32_t>((k % 8) + 8 * (32 + k / 2));
            int64_t found = -1;
            for (int64_t slot = 0; slot < TAG_NUM; slot++) {
                if (tagData[slot] == missIdx) {
                    found = slot;
                    break;
                }
            }
            if (found < 0 || cacheData[found * EMBEDDING_DIM] != static_cast<float>(missIdx)) {
                missInserted = false;
                break;
            }
        }
        Check(missInserted, "missed index inserted into cache with its data row");
    } else {
        // The data input of this step was filled with kSentinel, so the
        // equalities below only hold if the kernel really wrote the rows.
        bool flushOk = true;
        for (int64_t slot = 0; slot < TAG_NUM; slot++) {
            int32_t t = tagData[slot];
            if (t < 0 || t >= DATA_ROWS) {
                flushOk = false;
                break;
            }
            for (int64_t j = 0; j < EMBEDDING_DIM; j++) {
                if (dataData[t * EMBEDDING_DIM + j] != cacheData[slot * EMBEDDING_DIM + j]) {
                    flushOk = false;
                }
            }
        }
        Check(flushOk, "flush step: data[tag[slot]] == cache[slot] for all slots (all elements)");
        bool untouchedOk = true;
        int64_t untouchedRow = 510; // no slot holds this tag
        for (int64_t j = 0; j < EMBEDDING_DIM; j++) {
            if (dataData[untouchedRow * EMBEDDING_DIM + j] != kSentinel) {
                untouchedOk = false;
            }
        }
        Check(untouchedOk, "untouched row still holds the sentinel after flush (flush writes tagged rows only)");
        // README: a flush writes index_offset_list / not_in_cache_index_list /
        // not_in_cache_number as 0.
        bool zeroOutputsOk = notInNumData[0] == 0;
        for (int64_t i = 0; i < INDEX_LEN; i++) {
            zeroOutputsOk = zeroOutputsOk && offsetData[i] == 0 && notInListData[i] == 0;
        }
        Check(zeroOutputsOk, "flush step: index_offset_list / not_in_cache_index_list / not_in_cache_number are 0");
    }
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    const char* graphName = "tc_ge_irrun_lru_cache_v2";
    Graph graph(graphName);

    const char* deviceIdEnv = std::getenv("GEIR_DEVICE_ID");
    std::string deviceId = (deviceIdEnv != nullptr && deviceIdEnv[0] != '\0') ? deviceIdEnv : "0";
    std::map<AscendString, AscendString> globalOptions;
    globalOptions[ge::AscendString("ge.exec.deviceId")] = ge::AscendString(deviceId.c_str());
    globalOptions[ge::AscendString("ge.graphRunMode")] = ge::AscendString("1");
    Status ret = GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        printf("GEInitialize failed\n");
        return FAILED;
    }

    vector<ge::Tensor> input;
    vector<Operator> inputOps;
    vector<Operator> outputOps;
    ret = CreateOppInGraph(input, inputOps, outputOps, graph);
    if (ret != SUCCESS) {
        printf("CreateOppInGraph failed\n");
        GEFinalize();
        return FAILED;
    }
    graph.SetInputs(inputOps).SetOutputs(outputOps);

    std::map<AscendString, AscendString> buildOptions = {};
    Session* session = new Session(buildOptions);
    if (session == nullptr) {
        printf("create session failed\n");
        GEFinalize();
        return FAILED;
    }
    std::map<AscendString, AscendString> graphOptions = {};
    uint32_t graphId = 0;
    ret = session->AddGraph(graphId, graph, graphOptions);
    if (ret != SUCCESS) {
        printf("AddGraph failed\n");
        delete session;
        GEFinalize();
        return FAILED;
    }

    vector<ge::Tensor> output0;
    ret = session->RunGraph(graphId, input, output0);
    if (ret != SUCCESS) {
        printf("RunGraph(step0: is_last_call=0) failed, ret=%d\n", static_cast<int32_t>(ret));
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("RunGraph(step0: is_last_call=0) success\n");
    VerifyStep(output0, false);

    vector<ge::Tensor> input1;
    ge::Tensor tensor;
    int32_t tensorRet = RebuildTensor(input[0], tensor); // index_list: not consumed on the flush path
    input1.push_back(tensor);
    if (tensorRet == SUCCESS) {
        // data: sentinel-filled, the flush must overwrite the tagged rows
        tensorRet = SentinelTensor(output0[0], kSentinel, tensor);
        input1.push_back(tensor);
    }
    if (tensorRet == SUCCESS) {
        tensorRet = RebuildTensor(output0[1], tensor); // cache
        input1.push_back(tensor);
    }
    if (tensorRet == SUCCESS) {
        tensorRet = RebuildTensor(output0[2], tensor); // tag
        input1.push_back(tensor);
    }
    if (tensorRet == SUCCESS) {
        vector<int32_t> lastCallValue = {1};
        tensorRet = GenDataTensor({1}, DT_INT32, reinterpret_cast<const uint8_t*>(lastCallValue.data()), tensor);
        input1.push_back(tensor); // is_last_call = 1
    }
    if (tensorRet != SUCCESS) {
        printf("Build the flush-step inputs failed\n");
        delete session;
        GEFinalize();
        return FAILED;
    }
    vector<ge::Tensor> output1;
    ret = session->RunGraph(graphId, input1, output1);
    if (ret != SUCCESS) {
        printf("RunGraph(step1: is_last_call=1) failed, ret=%d\n", static_cast<int32_t>(ret));
        delete session;
        GEFinalize();
        return FAILED;
    }
    printf("RunGraph(step1: is_last_call=1) success\n");
    VerifyStep(output1, true);

    delete session;
    ret = GEFinalize();
    if (ret != SUCCESS) {
        printf("GEFinalize failed\n");
        return FAILED;
    }
    if (g_failedCount != 0) {
        printf("LRUCacheV2 geir example FAILED, failed checks: %d\n", g_failedCount);
        return FAILED;
    }
    printf("LRUCacheV2 geir example PASSED\n");
    return SUCCESS;
}
