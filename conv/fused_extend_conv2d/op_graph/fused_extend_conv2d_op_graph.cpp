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
 * \file fused_extend_conv2d_op_graph.cpp
 * \brief FusedExtendConv2D OpSelectFormat implementation. Supplies the input/output dtype and format lists when
 *        the format and unknownShapeFormat lists in the operator definition are empty.
 */

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "log/log.h"
#include "op_common/op_host/util/op_const_def.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
// Eight base dtype combinations (first four fp16 x fp16 w, last four int8 x int8 w). OpSelectFormat aligns all
// port lists by candidate index, so every base group is explicitly expanded across the five legal relu_value
// dtypes and scale_deq in {int64, uint64} x scale_req in {float32, int64, uint64}: 8 * 5 * 2 * 3 = 240 rows.
constexpr size_t DTYPE_BASE_COMBINATION_NUM = 8;
constexpr size_t RELU_VALUE_DTYPE_NUM = 5;
constexpr size_t SCALE_COMBINATION_NUM = 6;
constexpr size_t PER_BASE_COMBINATION_NUM = RELU_VALUE_DTYPE_NUM * SCALE_COMBINATION_NUM;
constexpr size_t DTYPE_COMBINATION_NUM = DTYPE_BASE_COMBINATION_NUM * PER_BASE_COMBINATION_NUM;

std::vector<std::string> ExpandBaseDtypes(const std::vector<std::string>& baseDtypes)
{
    std::vector<std::string> expanded;
    expanded.reserve(DTYPE_COMBINATION_NUM);
    for (const std::string& dtype : baseDtypes) {
        for (size_t i = 0; i < PER_BASE_COMBINATION_NUM; ++i) {
            expanded.push_back(dtype);
        }
    }
    return expanded;
}

std::vector<std::string> ExpandReluValueDtypes()
{
    std::vector<std::string> expanded;
    expanded.reserve(DTYPE_COMBINATION_NUM);
    for (size_t baseIdx = 0; baseIdx < DTYPE_BASE_COMBINATION_NUM; ++baseIdx) {
        for (const std::string& dtype : {"float16", "int8", "bfloat16", "float8_e4m3fn", "hifloat8"}) {
            for (size_t i = 0; i < SCALE_COMBINATION_NUM; ++i) {
                expanded.push_back(dtype);
            }
        }
    }
    return expanded;
}

void AddTensorSpec(nlohmann::json& jsonResult, const std::string& classify, const std::string& name,
                   const std::vector<std::string>& dtypes, const std::vector<std::string>& formats)
{
    jsonResult[classify] = {
        {"name", name},
        {"dtype",
         [&] {
             std::string joined;
             for (size_t i = 0; i < dtypes.size(); ++i) {
                 joined += (i == 0 ? "" : ",") + dtypes[i];
             }
             return joined;
         }()},
        {"format",
         [&] {
             std::string joined;
             for (size_t i = 0; i < formats.size(); ++i) {
                 joined += (i == 0 ? "" : ",") + formats[i];
             }
             return joined;
         }()},
    };
    // unknownshape_format is the same as format.
    jsonResult[classify]["unknownshape_format"] = jsonResult[classify]["format"];
}

ge::graphStatus FusedExtendConv2dOpSelectFormatImpl(ge::AscendString& result)
{
    const std::vector<std::string> fp16Fp16Int8Int8 = ExpandBaseDtypes(
        {"float16", "float16", "float16", "float16", "int8", "int8", "int8", "int8"});
    const std::vector<std::string> fp16Fp16Int32Int32 = ExpandBaseDtypes(
        {"float16", "float16", "float16", "float16", "int32", "int32", "int32", "int32"});
    // relu_value is an optional ND operand validated against the prototype/Host whitelist independently of the
    // x/filter combination: fp16, int8, bf16, fp8 e4m3fn and hifloat8 are all legal callers. Each base group must
    // carry every legal relu_value dtype at its own aligned candidate indices.
    const std::vector<std::string> reluValueDtypes = ExpandReluValueDtypes();
    std::vector<std::string> scaleDeqDtypes;
    std::vector<std::string> scaleReqDtypes;
    scaleDeqDtypes.reserve(DTYPE_COMBINATION_NUM);
    scaleReqDtypes.reserve(DTYPE_COMBINATION_NUM);
    for (size_t baseIdx = 0; baseIdx < DTYPE_BASE_COMBINATION_NUM; ++baseIdx) {
        for (size_t reluIdx = 0; reluIdx < RELU_VALUE_DTYPE_NUM; ++reluIdx) {
            for (const std::string& deqDtype : {"int64", "uint64"}) {
                for (const std::string& reqDtype : {"float32", "int64", "uint64"}) {
                    scaleDeqDtypes.push_back(deqDtype);
                    scaleReqDtypes.push_back(reqDtype);
                }
            }
        }
    }
    const std::vector<std::string> float32All(DTYPE_COMBINATION_NUM, "float32");
    const std::vector<std::string> float16All(DTYPE_COMBINATION_NUM, "float16");
    const std::vector<std::string> output0Dtypes = ExpandBaseDtypes(
        {"float16", "float16", "int8", "int8", "float16", "float16", "int8", "int8"});
    const std::vector<std::string> output1Dtypes = ExpandBaseDtypes(
        {"float16", "int8", "float16", "int8", "float16", "int8", "float16", "int8"});
    const std::vector<std::string> nchwAll(DTYPE_COMBINATION_NUM, "NCHW");
    const std::vector<std::string> ndAll(DTYPE_COMBINATION_NUM, "ND");
    const std::vector<std::string> fractalZAll(DTYPE_COMBINATION_NUM, "FRACTAL_Z");

    nlohmann::json jsonResult = nlohmann::json::object();
    AddTensorSpec(jsonResult, "input0", "x", fp16Fp16Int8Int8, nchwAll);
    AddTensorSpec(jsonResult, "input1", "filter", fp16Fp16Int8Int8, fractalZAll);
    jsonResult["input1"]["sub_format"] = "0";
    AddTensorSpec(jsonResult, "input2", "bias", fp16Fp16Int32Int32, ndAll);
    AddTensorSpec(jsonResult, "input3", "x2", float16All, ndAll);
    AddTensorSpec(jsonResult, "input4", "relu_weight", float32All, ndAll);
    AddTensorSpec(jsonResult, "input5", "relu_value", reluValueDtypes, ndAll);
    AddTensorSpec(jsonResult, "input6", "scale_deq", scaleDeqDtypes, ndAll);
    AddTensorSpec(jsonResult, "input7", "scale_req", scaleReqDtypes, ndAll);
    AddTensorSpec(jsonResult, "input8", "offset_req", float32All, ndAll);
    AddTensorSpec(jsonResult, "output0", "y", output0Dtypes, nchwAll);
    AddTensorSpec(jsonResult, "output1", "y_req", output1Dtypes, nchwAll);

    OP_LOGD("", "[OpSelectFormat] FusedExtendConv2dOpSelectFormatImpl: json result = %s", jsonResult.dump().c_str());
    result = ge::AscendString(jsonResult.dump().c_str());
    return ge::GRAPH_SUCCESS;
}
} // namespace

// OpSelectFormat takes effect only when the operator information library format and unknownShapeFormat are empty.
static ge::graphStatus FusedExtendConv2dOpSelectFormat(const gert::OpCheckContext* context, ge::AscendString& result)
{
    OP_LOGD(context == nullptr ? "" : context->GetNodeName(),
            "[OpSelectFormat] FusedExtendConv2dOpSelectFormat enter.");
    return FusedExtendConv2dOpSelectFormatImpl(result);
}

IMPL_OP(FusedExtendConv2D).OpSelectFormat(FusedExtendConv2dOpSelectFormat);
} // namespace ops
