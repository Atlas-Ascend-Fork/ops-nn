/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "base/err_mgr.h"
#include "infershape_test_util.h"
#include "../../../op_graph/swiglu_hi_f4_quant_proto.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

namespace {
class ScopedErrorContext {
public:
    ScopedErrorContext() : savedContext_(error_message::GetErrMgrContext())
    {
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    ~ScopedErrorContext()
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    captured.count = errors.size();
    if (errors.empty()) {
        return captured;
    }
    const auto& error = errors.back();
    captured.code = error.error_id == nullptr ? "" : error.error_id.get();
    for (const auto& key : error.args_key) {
        captured.keys.emplace_back(key == nullptr ? "" : key.get());
    }
    for (const auto& value : error.args_value) {
        captured.values.emplace_back(value == nullptr ? "" : value.get());
    }
    return captured;
}

std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}

void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode,
                             const std::map<std::string, std::string>& expectedFields)
{
    EXPECT_EQ(error.count, 1U) << "actual code=" << error.code;
    EXPECT_EQ(error.code, expectedCode);
    const size_t expectedArgCount = (expectedCode == "EZ1008" || expectedCode == "EZ0004") ? 2U : 4U;
    EXPECT_EQ(error.keys.size(), expectedArgCount);
    EXPECT_EQ(error.values.size(), expectedArgCount);
    const std::string opNameKey = expectedCode == "EZ1008" ? "opName" : "op_name";
    EXPECT_NE(ErrorValue(error, opNameKey), "<missing:" + opNameKey + ">");
    EXPECT_NE(ErrorValue(error, opNameKey), "");
    for (const auto& field : expectedFields) {
        if (field.second == "<present>") {
            EXPECT_NE(ErrorValue(error, field.first), "<missing:" + field.first + ">");
            EXPECT_NE(ErrorValue(error, field.first), "");
        } else {
            EXPECT_EQ(ErrorValue(error, field.first), field.second);
        }
    }
}

const Runtime2TestParam kInferShapeParam{
    {"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias", "axis", "scale_alg"}};

void ExpectInferShapeError(ge::op::SwigluHiF4Quant& op, const std::string& expectedCode,
                           const std::map<std::string, std::string>& expectedFields)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(InferShapeTest(op, kInferShapeParam), ge::GRAPH_FAILED);
    ExpectSingleFormalError(CaptureError(), expectedCode, expectedFields);
}

class SwigluHiF4QuantTest : public testing::Test {
protected:
    static void SetUpTestCase() { (void)Ops::Base::ToString(ge::DT_FLOAT16); }
    static void TearDownTestCase() { std::cout << "SwigluHiF4QuantTest TearDown" << std::endl; }
};

TEST_F(SwigluHiF4QuantTest, infershape_case_fp16)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({8, 128, 8192});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param{
        {"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias", "axis", "scale_alg"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {8, 128, 4096};
    std::vector<int64_t> expectedScaleShape = {8, 128, 64, 1};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(outputScale.GetShape().GetDims(), expectedScaleShape);
}

TEST_F(SwigluHiF4QuantTest, infershape_case_bf16)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({4, 64, 2048});
    xDesc.SetDataType(ge::DT_BF16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param{
        {"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias", "axis", "scale_alg"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {4, 64, 1024};
    std::vector<int64_t> expectedScaleShape = {4, 64, 16, 1};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(outputScale.GetShape().GetDims(), expectedScaleShape);
}

TEST_F(SwigluHiF4QuantTest, infershape_case_2d_shape)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({256, 4096});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param{
        {"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias", "axis", "scale_alg"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {256, 2048};
    std::vector<int64_t> expectedScaleShape = {256, 32, 1};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(outputScale.GetShape().GetDims(), expectedScaleShape);
}

TEST_F(SwigluHiF4QuantTest, infershape_case_4d_shape)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({2, 4, 16, 2048});
    xDesc.SetDataType(ge::DT_BF16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param{
        {"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias", "axis", "scale_alg"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {2, 4, 16, 1024};
    std::vector<int64_t> expectedScaleShape = {2, 4, 16, 16, 1};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(outputScale.GetShape().GetDims(), expectedScaleShape);
}

TEST_F(SwigluHiF4QuantTest, infershape_case_dynamic_shape)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({-2});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param{
        {"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias", "axis", "scale_alg"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {-2};
    std::vector<int64_t> expectedScaleShape = {-2};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(outputScale.GetShape().GetDims(), expectedScaleShape);
}

TEST_F(SwigluHiF4QuantTest, infershape_error_invalid_dim_not_divisible_by_2)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({4, 64, 1023});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    ExpectInferShapeError(op, "EZ0009",
                          {{"param_name", "x"},
                           {"incorrect_shape", "[4, 64, 1023]"},
                           {"reason", "dim[2] of x (activate_dim) must be divisible by 2, but is 1023"}});
}

TEST_F(SwigluHiF4QuantTest, infershape_error_rank_1)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({8192});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    ExpectInferShapeError(
        op, "EZ0012", {{"param_name", "x"}, {"incorrect_dim", "1D"}, {"reason", "rank of x must be greater than 1"}});
}

TEST_F(SwigluHiF4QuantTest, infershape_error_rank_exceed_max)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({1, 2, 3, 4, 5, 6, 7, 128});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    ExpectInferShapeError(op, "EZ0012",
                          {{"param_name", "x"}, {"incorrect_dim", "8D"}, {"reason", "rank of x must be in [1, 7]"}});
}

TEST_F(SwigluHiF4QuantTest, infershape_error_activate_dim_out_of_range)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({4, 64, 2048});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);
    op.SetAttr("activate_dim", static_cast<int64_t>(3));

    ExpectInferShapeError(op, "EZ0026",
                          {{"param_name", "activate_dim"},
                           {"incorrect_value", "3"},
                           {"reason", "activate_dim must be smaller than rank(x), rank(x) is 3"}});
}

TEST_F(SwigluHiF4QuantTest, infershape_error_axis_out_of_range)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({4, 64, 2048});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);
    op.SetAttr("axis", static_cast<int64_t>(3));

    ExpectInferShapeError(op, "EZ0026",
                          {{"param_name", "axis"},
                           {"incorrect_value", "3"},
                           {"reason", "axis must be smaller than rank(x), rank(x) is 3"}});
}

TEST_F(SwigluHiF4QuantTest, infershape_error_group_index_rank)
{
    ge::op::SwigluHiF4Quant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({4, 64, 2048});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);
    ge::TensorDesc groupDesc;
    ge::Shape groupShape({2, 4});
    groupDesc.SetDataType(ge::DT_INT32);
    groupDesc.SetShape(groupShape);
    groupDesc.SetOriginShape(groupShape);
    op.UpdateInputDesc("group_index", groupDesc);

    ExpectInferShapeError(
        op, "EZ0012",
        {{"param_name", "group_index"}, {"incorrect_dim", "2D"}, {"reason", "rank of group_index must be 1"}});
}

} // namespace
