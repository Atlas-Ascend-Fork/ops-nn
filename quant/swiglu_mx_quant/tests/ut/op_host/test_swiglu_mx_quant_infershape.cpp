/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <string>
#include <vector>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "base/err_mgr.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../op_graph/swiglu_mx_quant_proto.h"

namespace {
class SwigluMxQuantTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SwigluMxQuantTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SwigluMxQuantTest TearDown" << std::endl; }
};

TEST_F(SwigluMxQuantTest, SwigluMxQuant_infershape_case_0_fp16)
{
    ge::op::SwigluMxQuant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({8, 128, 8192});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param{{"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias",
                             "group_mode", "axis", "dst_type", "round_mode", "scale_alg", "max_dtype_value"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {8, 128, 4096};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
}

TEST_F(SwigluMxQuantTest, SwigluMxQuant_infershape_case_1_bf16)
{
    ge::op::SwigluMxQuant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({4, 64, 2048});
    xDesc.SetDataType(ge::DT_BF16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param{{"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias",
                             "group_mode", "axis", "dst_type", "round_mode", "scale_alg", "max_dtype_value"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    std::vector<int64_t> expectedYShape = {4, 64, 1024};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
}

TEST_F(SwigluMxQuantTest, SwigluMxQuant_infershape_case_dynamic_shape)
{
    ge::op::SwigluMxQuant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({-2});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param{{"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias",
                             "group_mode", "axis", "dst_type", "round_mode", "scale_alg", "max_dtype_value"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto outputY = op.GetOutputDesc(0);
    auto outputScale = op.GetOutputDesc(1);
    std::vector<int64_t> expectedYShape = {-2};
    std::vector<int64_t> expectedScaleShape = {-2};
    EXPECT_EQ(outputY.GetShape().GetDims(), expectedYShape);
    EXPECT_EQ(outputScale.GetShape().GetDims(), expectedScaleShape);
}

TEST_F(SwigluMxQuantTest, SwigluMxQuant_infershape_error_invalid_dim)
{
    ge::op::SwigluMxQuant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({4, 64, 1023});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param{{"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias",
                             "group_mode", "axis", "dst_type", "round_mode", "scale_alg", "max_dtype_value"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(SwigluMxQuantTest, SwigluMxQuant_infershape_error_invalid_axis)
{
    ge::op::SwigluMxQuant op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({4, 64, 2048});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);
    op.SetAttr("axis", 3);

    Runtime2TestParam param{{"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha", "glu_bias",
                             "group_mode", "axis", "dst_type", "round_mode", "scale_alg", "max_dtype_value"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

namespace {
void UpdateInputXAndGroup(ge::op::SwigluMxQuant& op, const std::vector<int64_t>& xDims,
                          const std::vector<int64_t>& groupDims, ge::DataType xDtype = ge::DT_FLOAT16)
{
    ge::TensorDesc xDesc;
    ge::Shape xShape(xDims);
    xDesc.SetDataType(xDtype);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);

    ge::TensorDesc groupDesc;
    ge::Shape groupShape(groupDims);
    groupDesc.SetDataType(ge::DT_INT32);
    groupDesc.SetShape(groupShape);
    groupDesc.SetOriginShape(groupShape);
    op.UpdateInputDesc("group_index", groupDesc);
}

const Runtime2TestParam kGroupParam{{"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha",
                                     "glu_bias", "group_mode", "axis", "dst_type", "round_mode", "scale_alg",
                                     "max_dtype_value"}};
} // namespace

// group_index 存在，但 activate_dim 与 axis 均为尾轴（-1）时，x 允许大于 2 维（修复前会误报错）
TEST_F(SwigluMxQuantTest, SwigluMxQuant_infershape_group_rank3_tail_axis_success)
{
    ge::op::SwigluMxQuant op;
    UpdateInputXAndGroup(op, {4, 64, 2048}, {8});
    op.SetAttr("activate_dim", static_cast<int64_t>(-1));
    op.SetAttr("axis", static_cast<int64_t>(-1));

    EXPECT_EQ(InferShapeTest(op, kGroupParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({4, 64, 1024}));
}

// group_index 存在，且 axis 为非尾轴（-2）时，x 必须为 2 维，rank=3 应报错
TEST_F(SwigluMxQuantTest, SwigluMxQuant_infershape_group_rank3_nontail_axis_failed)
{
    ge::op::SwigluMxQuant op;
    UpdateInputXAndGroup(op, {4, 64, 2048}, {8});
    op.SetAttr("activate_dim", static_cast<int64_t>(-1));
    op.SetAttr("axis", static_cast<int64_t>(-2));

    EXPECT_EQ(InferShapeTest(op, kGroupParam), ge::GRAPH_FAILED);
}

// group_index 存在，axis 为非尾轴（-2），x 为 2 维时应通过
TEST_F(SwigluMxQuantTest, SwigluMxQuant_infershape_group_rank2_nontail_axis_success)
{
    ge::op::SwigluMxQuant op;
    UpdateInputXAndGroup(op, {64, 2048}, {8});
    op.SetAttr("activate_dim", static_cast<int64_t>(-1));
    op.SetAttr("axis", static_cast<int64_t>(-2));

    EXPECT_EQ(InferShapeTest(op, kGroupParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({64, 1024}));
}

// ---------------------------------------------------------------------------
// 错误码负向用例：断言 ErrorManager 精确码、Arglist 关键字段与首错唯一（count==1）。
// ---------------------------------------------------------------------------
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

    ScopedErrorContext(const ScopedErrorContext&) = delete;
    ScopedErrorContext& operator=(const ScopedErrorContext&) = delete;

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

void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode, size_t expectedArgCount)
{
    EXPECT_EQ(error.count, 1U) << "expected exactly one first error, actual code=" << error.code;
    EXPECT_EQ(error.code, expectedCode);
    EXPECT_EQ(error.keys.size(), expectedArgCount);
    EXPECT_EQ(error.values.size(), expectedArgCount);
}

const Runtime2TestParam kErrCodeParam{{"activate_dim", "activate_left", "swiglu_mode", "clamp_limit", "glu_alpha",
                                       "glu_bias", "group_mode", "axis", "dst_type", "round_mode", "scale_alg",
                                       "max_dtype_value"}};

void UpdateInputX(ge::op::SwigluMxQuant& op, const std::vector<int64_t>& xDims)
{
    ge::TensorDesc xDesc;
    ge::Shape xShape(xDims);
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    op.UpdateInputDesc("x", xDesc);
}

class SwigluMxQuantInfershapeErrorCodeTest : public testing::Test {
protected:
    // 单算子 UT 不链接 libops_base.so，引用 Ops::Base::ToString 强制链入 log.cpp.o，
    // 使其 REG_FORMAT_ERROR_MSG 在 static-init 阶段注册 EZ0001~EZ0038 模板。
    static void SetUpTestCase() { (void)Ops::Base::ToString(ge::DT_FLOAT16); }
};

TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_x_rank_lt2_reports_ez0012_once)
{
    ge::op::SwigluMxQuant op;
    UpdateInputX(op, {128});
    ScopedErrorContext errorContext;
    EXPECT_EQ(InferShapeTest(op, kErrCodeParam), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0012", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "op_name"), "SwigluMxQuant");
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "1D");
    EXPECT_EQ(ErrorValue(error, "reason"), "rank of x must be >= 2");
}

TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_activate_dim_odd_reports_ez0009_once)
{
    ge::op::SwigluMxQuant op;
    UpdateInputX(op, {4, 64, 1023});
    ScopedErrorContext errorContext;
    EXPECT_EQ(InferShapeTest(op, kErrCodeParam), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "[4, 64, 1023]");
    EXPECT_EQ(ErrorValue(error, "reason"), "dim[2] of x (activate_dim) must be divisible by 2, but is 1023");
}

TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_axis_out_of_range_reports_ez0026_once)
{
    ge::op::SwigluMxQuant op;
    UpdateInputX(op, {4, 64, 2048});
    op.SetAttr("axis", static_cast<int64_t>(3));
    ScopedErrorContext errorContext;
    EXPECT_EQ(InferShapeTest(op, kErrCodeParam), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "axis");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "3");
    EXPECT_EQ(ErrorValue(error, "reason"), "axis must be in [-rank(x), rank(x) - 1], rank(x) is 3");
}

TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_group_index_rank_not1_reports_ez0012_once)
{
    ge::op::SwigluMxQuant op;
    UpdateInputXAndGroup(op, {4, 64, 2048}, {2, 4});
    ScopedErrorContext errorContext;
    EXPECT_EQ(InferShapeTest(op, kErrCodeParam), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0012", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "group_index");
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "2D");
    EXPECT_EQ(ErrorValue(error, "reason"), "rank of group_index must be 1");
}

TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_group_nontail_axis_rank3_reports_ez0012_once)
{
    ge::op::SwigluMxQuant op;
    UpdateInputXAndGroup(op, {4, 64, 2048}, {8});
    op.SetAttr("activate_dim", static_cast<int64_t>(-1));
    op.SetAttr("axis", static_cast<int64_t>(-2));
    ScopedErrorContext errorContext;
    EXPECT_EQ(InferShapeTest(op, kErrCodeParam), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0012", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "3D");
    EXPECT_EQ(ErrorValue(error, "reason"),
              "rank of x must be 2 when group_index is provided and activate_dim or axis is not the last axis");
}

// 输入 x 的 shape 对象不可达（IOInstanceNum 输入实例 0）：正式首报 EZ0004（param_name=x）
TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_input_shape_unreachable_reports_ez0004_once)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SwigluMxQuant")->infer_shape;
    gert::OpInferShapeContextBuilder builder;
    builder.OpType("SwigluMxQuant").OpName("SwigluMxQuant");
    builder.IONum(1, 2);
    builder.OutputTensorDesc(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetInputShape(0), nullptr);

    ScopedErrorContext errorContext;
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004", 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "op_name"), "SwigluMxQuant");
}

// 输出 y 的 shape 对象不可达（IOInstanceNum 输出实例 0）：正式首报 EZ0004（param_name=y）
TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_output_shape_unreachable_reports_ez0004_once)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SwigluMxQuant")->infer_shape;
    gert::Tensor inputTensor;
    gert::OpInferShapeContextBuilder builder;
    builder.OpType("SwigluMxQuant").OpName("SwigluMxQuant");
    builder.IOInstanceNum(std::vector<uint32_t>{1}, std::vector<uint32_t>{0});
    builder.InputTensors({&inputTensor});
    builder.OutputTensorDesc(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);

    ScopedErrorContext errorContext;
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004", 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "y");
}

TEST_F(SwigluMxQuantInfershapeErrorCodeTest, inferdatatype_invalid_dst_type_reports_ez0026_once)
{
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SwigluMxQuant")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);
    ge::DataType inputXRef = ge::DT_FLOAT16;
    ge::DataType outputYRef = ge::DT_FLOAT8_E4M3FN;
    ge::DataType outputScaleRef = ge::DT_FLOAT8_E8M0;
    auto holder = gert::InferDataTypeContextFaker()
                      .SetOpType("SwigluMxQuant")
                      .NodeIoNum(1, 2)
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"swiglu_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"clamp_limit", Ops::NN::AnyValue::CreateFrom<float>(7.0f)},
                                  {"glu_alpha", Ops::NN::AnyValue::CreateFrom<float>(1.702f)},
                                  {"glu_bias", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"group_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(99)},
                                  {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
                                  {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"max_dtype_value", Ops::NN::AnyValue::CreateFrom<float>(0.0f)}})
                      .InputDataTypes({&inputXRef})
                      .OutputDataTypes({&outputYRef, &outputScaleRef})
                      .Build();
    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);

    ScopedErrorContext errorContext;
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "dst_type");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "99");
    EXPECT_EQ(ErrorValue(error, "reason"),
              "dst_type must be one of 40(FLOAT4_E2M1), 41(FLOAT4_E1M2), 36(FLOAT8_E4M3FN) or 35(FLOAT8_E5M2)");
}

// 框架契约：dst_type 属性指针不可达（属性数组缺位）→ 正式首报 EZ1008（tiling/infer 执行失败，Arglist: opName, reason）
TEST_F(SwigluMxQuantInfershapeErrorCodeTest, inferdatatype_missing_dst_type_attr_reports_ez1008_once)
{
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SwigluMxQuant")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);
    ge::DataType inputXRef = ge::DT_FLOAT16;
    ge::DataType outputYRef = ge::DT_FLOAT8_E4M3FN;
    ge::DataType outputScaleRef = ge::DT_FLOAT8_E8M0;
    auto holder = gert::InferDataTypeContextFaker()
                      .SetOpType("SwigluMxQuant")
                      .NodeIoNum(1, 2)
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({})
                      .InputDataTypes({&inputXRef})
                      .OutputDataTypes({&outputYRef, &outputScaleRef})
                      .Build();
    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);

    ScopedErrorContext errorContext;
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), "SwigluMxQuant");
    EXPECT_EQ(ErrorValue(error, "reason"), "attr dst_type is null");
}

// ---------------------------------------------------------------------------
// 逐点用例（行号为整改后 swiglu_mx_quant_infershape.cpp 的上报点行号）
// ---------------------------------------------------------------------------

using AttrPair = std::pair<std::string, Ops::NN::AnyValue>;

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape{};
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

gert::KernelRunContextHolder BuildInferShapeRaw(const std::vector<int64_t>& xDims, const std::vector<int64_t>& yDims,
                                                const std::vector<int64_t>& scaleDims, bool withMxscaleShape,
                                                const std::vector<AttrPair>& attrs,
                                                std::vector<gert::StorageShape>& keepAlive)
{
    keepAlive.push_back(MakeStorageShape(xDims));
    keepAlive.push_back(MakeStorageShape(yDims));
    keepAlive.push_back(MakeStorageShape(scaleDims));
    auto faker = gert::InferShapeContextFaker();
    faker.SetOpType("SwigluMxQuant");
    faker.NodeIoNum(1, 2);
    faker.IrInstanceNum({1U}, {1U, withMxscaleShape ? 1U : 0U});
    faker.NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.NodeOutputTd(1, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.InputShapes({&keepAlive[0]});
    std::vector<gert::StorageShape*> outputShapes = {&keepAlive[1]};
    if (withMxscaleShape) {
        outputShapes.push_back(&keepAlive[2]);
    }
    faker.OutputShapes(outputShapes);
    for (const auto& attrPair : attrs) {
        attrPair.second.SetAttr(attrPair.first, faker);
    }
    return faker.Build();
}

ge::graphStatus RunInferShapeRaw(gert::KernelRunContextHolder& holder)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SwigluMxQuant")->infer_shape;
    return inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
}

// L74：属性数组为空 → activate_dim 属性指针不可达 → EZ1008
TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_l74_activate_dim_attr_null_reports_ez1008_once)
{
    std::vector<gert::StorageShape> keepAlive;
    auto holder = BuildInferShapeRaw({2, 64}, {2, 32}, {2, 1, 2}, true, {}, keepAlive);
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunInferShapeRaw(holder), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), "SwigluMxQuant");
    EXPECT_EQ(ErrorValue(error, "reason"), "attr activate_dim is null");
}

// L76：属性数组只有 activate_dim → axis（索引 7）属性指针不可达 → EZ1008
TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_l76_axis_attr_null_reports_ez1008_once)
{
    std::vector<gert::StorageShape> keepAlive;
    auto holder = BuildInferShapeRaw({2, 64}, {2, 32}, {2, 1, 2}, true,
                                     {{"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}}, keepAlive);
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunInferShapeRaw(holder), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), "SwigluMxQuant");
    EXPECT_EQ(ErrorValue(error, "reason"), "attr axis is null");
}

// L90：activate_dim ≥ rank(x)（rank=3，activate_dim=3）→ EZ0026
TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_l90_activate_dim_out_of_range_reports_ez0026_once)
{
    ge::op::SwigluMxQuant op;
    UpdateInputX(op, {4, 64, 2048});
    op.SetAttr("activate_dim", static_cast<int64_t>(3));
    ScopedErrorContext errorContext;
    EXPECT_EQ(InferShapeTest(op, kErrCodeParam), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0026", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "activate_dim");
    EXPECT_EQ(ErrorValue(error, "incorrect_value"), "3");
    EXPECT_EQ(ErrorValue(error, "reason"), "activate_dim must be in [-rank(x), rank(x) - 1], rank(x) is 3");
}

// L175：mxscale 输出 shape 对象不可达（输出实例 0）→ EZ0004（param_name=mxscale）
TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_l175_mxscale_shape_unreachable_reports_ez0004_once)
{
    std::vector<gert::StorageShape> keepAlive;
    auto holder = BuildInferShapeRaw({2, 64}, {2, 32}, {2, 1, 2}, false,
                                     {{"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                      {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                      {"swiglu_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                      {"clamp_limit", Ops::NN::AnyValue::CreateFrom<float>(7.0f)},
                                      {"glu_alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                      {"glu_bias", Ops::NN::AnyValue::CreateFrom<float>(1.702f)},
                                      {"group_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                      {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}},
                                     keepAlive);
    ASSERT_EQ(holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1), nullptr);
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunInferShapeRaw(holder), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0004", 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "mxscale");
    EXPECT_EQ(ErrorValue(error, "op_name"), "SwigluMxQuant");
}

// L178：rank(x)=8 > 7 → EZ0012
TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_l178_rank_gt7_reports_ez0012_once)
{
    ge::op::SwigluMxQuant op;
    UpdateInputX(op, {1, 1, 1, 1, 1, 1, 1, 64});
    ScopedErrorContext errorContext;
    EXPECT_EQ(InferShapeTest(op, kErrCodeParam), ge::GRAPH_FAILED);
    const auto error = CaptureError();

    ExpectSingleFormalError(error, "EZ0012", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "8D");
    EXPECT_EQ(ErrorValue(error, "reason"), "rank of x must be in [1, 7]");
}

// 正例控制组：合法输入 GRAPH_SUCCESS，且 ErrorManager 不产生任何记录。
TEST_F(SwigluMxQuantInfershapeErrorCodeTest, infershape_valid_reports_no_error)
{
    ge::op::SwigluMxQuant op;
    UpdateInputX(op, {8, 128, 8192});
    ScopedErrorContext errorContext;
    EXPECT_EQ(InferShapeTest(op, kErrCodeParam), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), std::vector<int64_t>({8, 128, 4096}));

    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "valid case must not report any error, actual code=" << error.code;
    EXPECT_TRUE(error.code.empty());
}

} // namespace
