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
 * \file test_fused_extend_conv2d_dtype_infershape.cpp
 * \brief UT for FusedExtendConv2D InferDataType with the latest prototype:
 *        inputs scale_deq(6) / scale_req(7) / offset_req(8); attrs y_dtype(9) / y_req_dtype(10) /
 *        act_type(11) / fuse_type(12); requantization is determined by scale_req/offset_req presence.
 */
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"

namespace {
constexpr int32_t INPUT_FILTER_INDEX = 1;
constexpr int32_t INPUT_SCALE_DEQ_INDEX = 6;
constexpr int32_t INPUT_SCALE_REQ_INDEX = 7;
constexpr int32_t INPUT_OFFSET_REQ_INDEX = 8;
constexpr int32_t OUTPUT_INDEX_1 = 1;
constexpr size_t OUTPUT_NUM = 2;

#define ZZ_FUSED_INFER_CTX(faker)                                                                     \
    faker.SetOpType("FusedExtendConv2D")                                                              \
        .NodeIoNum(ioNum, OUTPUT_NUM)                                                                 \
        .IrInstanceNum(instanceNum)                                                                   \
        .NodeInputTd(0, xDtype, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)                     \
        .NodeInputTd(INPUT_FILTER_INDEX, xDtype, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)    \
        .NodeOutputTd(0, ge::DT_UNDEFINED, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)          \
        .NodeOutputTd(1, ge::DT_UNDEFINED, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)          \
        .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},   \
                    {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},      \
                    {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})}, \
                    {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},                            \
                    {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},              \
                    {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},                          \
                    {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},               \
                    {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},             \
                    {"op_impl_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},                      \
                    {"dual_output", Ops::NN::AnyValue::CreateFrom<bool>(dualOutput)},                 \
                    {"y_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(yDtypeValue)},                 \
                    {"y_req_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(yReqDtypeValue)},          \
                    {"act_type", Ops::NN::AnyValue::CreateFrom<std::string>(actType)},                \
                    {"fuse_type", Ops::NN::AnyValue::CreateFrom<std::string>(fuseType)}})

class TestFusedExtendConv2DInferDtype : public testing::Test {
protected:
    static std::pair<ge::DataType, ge::DataType> Infer(ge::DataType xDtype, bool withScaleDeq, bool withScaleReq,
                                                       bool withOffsetReq, bool dualOutput, int64_t yDtypeValue = -1,
                                                       int64_t yReqDtypeValue = -1, const std::string& actType = "silu",
                                                       const std::string& fuseType = "add")
    {
        int32_t maxInputIndex = withOffsetReq ?
                                    INPUT_OFFSET_REQ_INDEX :
                                    (withScaleReq ? INPUT_SCALE_REQ_INDEX :
                                                    (withScaleDeq ? INPUT_SCALE_DEQ_INDEX : INPUT_FILTER_INDEX));
        const size_t ioNum = static_cast<size_t>(maxInputIndex) + 1;
        std::vector<uint32_t> instanceNum(ioNum, 0);
        instanceNum[0] = 1;
        instanceNum[INPUT_FILTER_INDEX] = 1;
        if (withScaleDeq) {
            instanceNum[INPUT_SCALE_DEQ_INDEX] = 1;
        }
        if (withScaleReq) {
            instanceNum[INPUT_SCALE_REQ_INDEX] = 1;
        }
        if (withOffsetReq) {
            instanceNum[INPUT_OFFSET_REQ_INDEX] = 1;
        }
        ge::DataType y = ge::DT_UNDEFINED;
        ge::DataType yReq = ge::DT_UNDEFINED;
        auto holder = [&]() {
            gert::InferDataTypeContextFaker faker;
            (void)ZZ_FUSED_INFER_CTX(faker);
            if (withScaleDeq) {
                (void)faker.NodeInputTd(INPUT_SCALE_DEQ_INDEX, ge::DT_INT64, ge::Format::FORMAT_ND,
                                        ge::Format::FORMAT_ND);
            }
            if (withScaleReq) {
                (void)faker.NodeInputTd(INPUT_SCALE_REQ_INDEX, ge::DT_FLOAT, ge::Format::FORMAT_ND,
                                        ge::Format::FORMAT_ND);
            }
            if (withOffsetReq) {
                (void)faker.NodeInputTd(INPUT_OFFSET_REQ_INDEX, ge::DT_FLOAT, ge::Format::FORMAT_ND,
                                        ge::Format::FORMAT_ND);
            }
            return faker.InputDataTypes({&xDtype}).OutputDataTypes({&y, &yReq}).Build();
        }();
        auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedExtendConv2D")->infer_datatype;
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
        return {context->GetOutputDataType(0), context->GetOutputDataType(OUTPUT_INDEX_1)};
    }
};
} // namespace

// No scale_req/offset_req => no requant; y / y_req are fp16 placeholders for both fuse types.
TEST_F(TestFusedExtendConv2DInferDtype, add_family_without_requant_fp16)
{
    for (const char* fuseType : {"add", "add_relu"}) {
        auto dt = Infer(ge::DT_FLOAT16, false, false, false, false, -1, -1, "none", fuseType);
        EXPECT_EQ(dt.first, ge::DT_FLOAT16);
        EXPECT_EQ(dt.second, ge::DT_FLOAT16);
    }
}

// Requant single output: pass writes y_dtype/y_req_dtype=int8/int8.
TEST_F(TestFusedExtendConv2DInferDtype, add_quant_single_int8_output)
{
    for (const char* fuseType : {"add", "add_relu"}) {
        auto dt = Infer(ge::DT_INT8, true, true, true, false, static_cast<int64_t>(ge::DT_INT8),
                        static_cast<int64_t>(ge::DT_INT8), "silu", fuseType);
        EXPECT_EQ(dt.first, ge::DT_INT8);
        EXPECT_EQ(dt.second, ge::DT_INT8);
    }
}

// Requant dual output: y_dtype=fp16, y_req_dtype=int8.
TEST_F(TestFusedExtendConv2DInferDtype, add_quant_dual_fp16_int8_output)
{
    for (const char* fuseType : {"add", "add_relu"}) {
        auto dt = Infer(ge::DT_INT8, true, true, true, true, static_cast<int64_t>(ge::DT_FLOAT16),
                        static_cast<int64_t>(ge::DT_INT8), "silu", fuseType);
        EXPECT_EQ(dt.first, ge::DT_FLOAT16);
        EXPECT_EQ(dt.second, ge::DT_INT8);
    }
}

// No y_dtype/y_req_dtype hints: y follows Conv-side dtype; requant presence derives y_req int8.
TEST_F(TestFusedExtendConv2DInferDtype, fallback_dtype_rules)
{
    auto dt = Infer(ge::DT_INT8, true, false, false, false);
    EXPECT_EQ(dt.first, ge::DT_FLOAT16);
    EXPECT_EQ(dt.second, ge::DT_FLOAT16);

    dt = Infer(ge::DT_INT8, true, true, true, true);
    EXPECT_EQ(dt.first, ge::DT_FLOAT16);
    EXPECT_EQ(dt.second, ge::DT_INT8);

    dt = Infer(ge::DT_FLOAT16, false, true, false, false);
    EXPECT_EQ(dt.first, ge::DT_INT8);
    EXPECT_EQ(dt.second, ge::DT_INT8);

    // x int8 without scale_deq: graph fallback follows x (host rejects this form for conv dequant).
    dt = Infer(ge::DT_INT8, false, false, false, false);
    EXPECT_EQ(dt.first, ge::DT_INT8);
    EXPECT_EQ(dt.second, ge::DT_INT8);
}

// Explicit y_dtype/y_req_dtype from fusion pass: int8/int8, fp16/int8, fp16/fp16.
TEST_F(TestFusedExtendConv2DInferDtype, explicit_dtype_attrs_from_fusion_pass)
{
    auto dt = Infer(ge::DT_INT8, true, true, true, false, static_cast<int64_t>(ge::DT_INT8),
                    static_cast<int64_t>(ge::DT_INT8));
    EXPECT_EQ(dt.first, ge::DT_INT8);
    EXPECT_EQ(dt.second, ge::DT_INT8);

    dt = Infer(ge::DT_INT8, true, true, true, true, static_cast<int64_t>(ge::DT_FLOAT16),
               static_cast<int64_t>(ge::DT_INT8));
    EXPECT_EQ(dt.first, ge::DT_FLOAT16);
    EXPECT_EQ(dt.second, ge::DT_INT8);

    dt = Infer(ge::DT_FLOAT16, false, false, false, false, static_cast<int64_t>(ge::DT_FLOAT16),
               static_cast<int64_t>(ge::DT_FLOAT16));
    EXPECT_EQ(dt.first, ge::DT_FLOAT16);
    EXPECT_EQ(dt.second, ge::DT_FLOAT16);
}

// act_type none/silu and offset_req optionality do not change dtype rules; scale_req presence enables requant.
TEST_F(TestFusedExtendConv2DInferDtype, act_type_and_offset_presence_do_not_change_dtype_contract)
{
    for (const char* actType : {"none", "silu"}) {
        auto dt = Infer(ge::DT_FLOAT16, false, true, false, true, static_cast<int64_t>(ge::DT_FLOAT16),
                        static_cast<int64_t>(ge::DT_INT8), actType);
        EXPECT_EQ(dt.first, ge::DT_FLOAT16);
        EXPECT_EQ(dt.second, ge::DT_INT8);
    }
    auto noReq = Infer(ge::DT_FLOAT16, false, false, false, false, static_cast<int64_t>(ge::DT_FLOAT16),
                       static_cast<int64_t>(ge::DT_FLOAT16));
    EXPECT_EQ(noReq.first, ge::DT_FLOAT16);
    EXPECT_EQ(noReq.second, ge::DT_FLOAT16);
}
