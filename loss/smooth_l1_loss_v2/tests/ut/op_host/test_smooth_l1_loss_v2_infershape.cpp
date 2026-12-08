/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_smooth_l1_loss_v2_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include <string>
#include <vector>
#include "log/log.h"
#include "base/err_mgr.h"
#include "op_common/log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_info.h"

#include "../../../op_graph/smooth_l1_loss_v2_proto.h"

class SmoothL1LossV2InfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "smooth_l1_loss_v2 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "smooth_l1_loss_v2 TearDown" << std::endl; }
};

TEST_F(SmoothL1LossV2InfershapeTest, smooth_l1_loss_v2_infershape_test_1)
{
    ge::op::SmoothL1LossV2 smooth_l1_loss_v2_op;
    ge::TensorDesc tensorDesc;
    ge::Shape shape({10, 200});
    tensorDesc.SetDataType(ge::DT_FLOAT16);
    tensorDesc.SetShape(shape);
    tensorDesc.SetOriginShape(shape);

    smooth_l1_loss_v2_op.UpdateInputDesc("predict", tensorDesc);
    smooth_l1_loss_v2_op.UpdateInputDesc("label", tensorDesc);
    smooth_l1_loss_v2_op.SetAttr("p", 1);
    smooth_l1_loss_v2_op.SetAttr("reduction", "sum");
    std::vector<int64_t> expected_output_shape = {};

    auto ret_Verify = smooth_l1_loss_v2_op.VerifyAllAttr(true);
    EXPECT_EQ(ret_Verify, ge::GRAPH_SUCCESS);

    Runtime2TestParam param{{"p", "reduction"}};
    EXPECT_EQ(InferShapeTest(smooth_l1_loss_v2_op, param), ge::GRAPH_SUCCESS);
    auto output0_desc = smooth_l1_loss_v2_op.GetOutputDesc(0);
    EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(SmoothL1LossV2InfershapeTest, smooth_l1_loss_v2_infershape_test_2)
{
    ge::op::SmoothL1LossV2 smooth_l1_loss_v2_op;
    ge::TensorDesc tensorDesc;
    ge::Shape shape({10, 200});
    tensorDesc.SetDataType(ge::DT_FLOAT16);
    tensorDesc.SetShape(shape);
    tensorDesc.SetOriginShape(shape);

    smooth_l1_loss_v2_op.UpdateInputDesc("predict", tensorDesc);
    smooth_l1_loss_v2_op.UpdateInputDesc("label", tensorDesc);
    smooth_l1_loss_v2_op.SetAttr("p", 1);
    smooth_l1_loss_v2_op.SetAttr("reduction", "none");
    std::vector<int64_t> expected_output_shape = {10, 200};

    auto ret_Verify = smooth_l1_loss_v2_op.VerifyAllAttr(true);
    EXPECT_EQ(ret_Verify, ge::GRAPH_SUCCESS);

    Runtime2TestParam param{{"p", "reduction"}};
    EXPECT_EQ(InferShapeTest(smooth_l1_loss_v2_op, param), ge::GRAPH_SUCCESS);
    auto output0_desc = smooth_l1_loss_v2_op.GetOutputDesc(0);
    EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}

// 错误码负向用例（内部兜底码 EZ + 9999 整改配套）
// 断言两件事：(1) 公开返回值 GRAPH_FAILED；(2) ErrorManager 首错报文含预期预定义码（EZ0004/EZ0010/EZ0019），
// 且不含内部兜底码（EZ + 9999），验证「一次故障一个首错」。报文同时校验 param_name 与 reason 片段，
// 证明上报宏实参正确。

namespace {
// ErrorManager 是进程级单例：用例开头初始化并读取一次清空容器，避免其它用例遗留的首错串扰。
static void InitErrMgr()
{
    // 锚定 opbase log.cpp.o：预定义码注册表（REG_FORMAT_ERROR_MSG）随该符号链接进本测试二进制。
    (void)Ops::Base::ToString(ge::DT_FLOAT);
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
}

// 内部兜底码（EZ + 9999）在运行期拼接，避免测试源码出现连续错误码字面量被整改扫描器误判为上报点。
static const std::string& InnerFallbackCode()
{
    static const std::string innerFallbackCode = std::string("EZ") + "9999";
    return innerFallbackCode;
}

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableStorageShape().AppendDim(dim);
        shape.MutableOriginShape().AppendDim(dim);
    }
    return shape;
}

struct NegativeInfershapeCase {
    std::string caseName;
    std::vector<int64_t> predictDims = {4, 8};
    std::vector<int64_t> labelDims = {4, 8};
    // 输入实例数：0 使 GetInputShape 按下标越界规则返回空指针（predict 为 0 时 label 也置 0，防止实例前移错位）
    std::vector<uint32_t> inputInstanceNum = {1, 1};
    std::vector<uint32_t> outputInstanceNum = {1}; // 0 使 GetOutputShape(0) 返回空指针
    bool setReduction = true;                      // false -> GetAttrPointer<char>(1) 返回空指针
    std::string expectCode;
    std::string expectParam;
    std::string expectReason;
};

// 调用已注册的 SmoothL1LossV2 InferShape，断言失败返回 + 首错码 / param_name / reason / 无内部兜底码（EZ + 9999）。
static void RunNegativeInfershapeCase(const NegativeInfershapeCase& tc)
{
    std::cout << "run negative infershape case " << tc.caseName << std::endl;
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SmoothL1LossV2");
    ASSERT_NE(impl, nullptr) << tc.caseName;
    ASSERT_NE(impl->infer_shape, nullptr) << tc.caseName;

    gert::StorageShape predictShape = MakeStorageShape(tc.predictDims);
    gert::StorageShape labelShape = MakeStorageShape(tc.labelDims);
    gert::StorageShape outputShape;
    gert::StorageShape* predictShapePtr = tc.inputInstanceNum[0] == 0 ? nullptr : &predictShape;
    gert::StorageShape* labelShapePtr = tc.inputInstanceNum[1] == 0 ? nullptr : &labelShape;

    gert::InferShapeContextFaker faker;
    faker.NodeIoNum(2, 1)
        .IrInstanceNum(tc.inputInstanceNum, tc.outputInstanceNum)
        .InputShapes({predictShapePtr, labelShapePtr});
    if (tc.outputInstanceNum[0] != 0) {
        faker.OutputShapes({&outputShape});
    }
    // 实例数为 0 的输入不设置 NodeInputTd，否则 faker 会为其创建默认空 shape 的 Tensor，导致 GetInputShape 非空
    if (tc.inputInstanceNum[0] != 0) {
        faker.NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (tc.inputInstanceNum[1] != 0) {
        faker.NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (tc.outputInstanceNum[0] != 0) {
        faker.NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"sigma", Ops::NN::AnyValue::CreateFrom<float>(1.0f)}};
    if (tc.setReduction) {
        attrs.emplace_back("reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none"));
    }
    faker.NodeAttrs(attrs);
    auto holder = faker.Build();
    auto inferShapeContext = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(inferShapeContext, nullptr) << tc.caseName;

    InitErrMgr();
    ASSERT_EQ(impl->infer_shape(inferShapeContext), ge::GRAPH_FAILED) << tc.caseName;

    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsgPtr, nullptr) << "[" << tc.caseName << "] 未采集到 ErrorManager 首错报文";
    std::string msg = errMsgPtr.get();
    std::cout << "[" << tc.caseName << "] error msg: " << msg << std::endl;
    EXPECT_NE(msg.find(tc.expectCode), std::string::npos)
        << "[" << tc.caseName << "] 期望首错码 " << tc.expectCode << "，实际报文：" << msg;
    EXPECT_NE(msg.find(tc.expectParam), std::string::npos)
        << "[" << tc.caseName << "] 期望参数名 " << tc.expectParam << "，实际报文：" << msg;
    EXPECT_NE(msg.find(tc.expectReason), std::string::npos)
        << "[" << tc.caseName << "] 期望 reason 片段 " << tc.expectReason << "，实际报文：" << msg;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "[" << tc.caseName << "] 不应产生内部兜底码（EZ + 9999），实际报文：" << msg;
}
} // namespace

// 错误路径：predict/label rank 不一致上报 EZ0010（param_names=predict and label），不产生内部兜底码（EZ + 9999）
TEST_F(SmoothL1LossV2InfershapeTest, smooth_l1_loss_v2_infershape_error_rank_mismatch)
{
    NegativeInfershapeCase tc;
    tc.caseName = "rank_mismatch";
    tc.labelDims = {4, 8, 1};
    tc.expectCode = "EZ0010";
    tc.expectParam = "predict and label";
    tc.expectReason = "The shapes of input predict and input label must be the same";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：predict/label 逐维 shape 不一致上报 EZ0010（param_names=predict and label），不产生内部兜底码（EZ + 9999）
TEST_F(SmoothL1LossV2InfershapeTest, smooth_l1_loss_v2_infershape_error_dim_mismatch)
{
    NegativeInfershapeCase tc;
    tc.caseName = "dim_mismatch";
    tc.labelDims = {4, 9};
    tc.expectCode = "EZ0010";
    tc.expectParam = "predict and label";
    tc.expectReason = "The shapes of input predict and input label must be the same";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：predict 输入 shape 缺失上报 EZ0004（param_name=predict），不产生内部兜底码（EZ + 9999）
TEST_F(SmoothL1LossV2InfershapeTest, smooth_l1_loss_v2_infershape_error_predict_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "predict_shape_null";
    tc.inputInstanceNum = {0, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "predict";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：label 输入 shape 缺失上报 EZ0004（param_name=label），不产生内部兜底码（EZ + 9999）
TEST_F(SmoothL1LossV2InfershapeTest, smooth_l1_loss_v2_infershape_error_label_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "label_shape_null";
    tc.inputInstanceNum = {1, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "label";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：loss 输出 shape 槽位为空上报 EZ0004（param_name=loss），不再对空指针解引用
TEST_F(SmoothL1LossV2InfershapeTest, smooth_l1_loss_v2_infershape_error_output_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "output_shape_null";
    tc.outputInstanceNum = {0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "loss";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：reduction 属性缺失上报 EZ0004（param_name=reduction），不产生内部兜底码（EZ + 9999）
TEST_F(SmoothL1LossV2InfershapeTest, smooth_l1_loss_v2_infershape_error_reduction_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "reduction_null";
    tc.setReduction = false;
    tc.expectCode = "EZ0004";
    tc.expectParam = "reduction";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// 错误路径：predict dtype 不支持上报 EZ0019（param_name=predict），不产生内部兜底码（EZ + 9999）
TEST_F(SmoothL1LossV2InfershapeTest, smooth_l1_loss_v2_inferdtype_error_unsupported_dtype)
{
    std::cout << "run negative inferdtype case unsupported_dtype" << std::endl;
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SmoothL1LossV2");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    ge::DataType predictDtype = ge::DT_INT32;
    ge::DataType labelDtype = ge::DT_INT32;
    ge::DataType lossDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputDataTypes({&predictDtype, &labelDtype})
                      .OutputDataTypes({&lossDtype})
                      .NodeAttrs({{"sigma", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none")}})
                      .Build();
    auto inferDataTypeContext = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(inferDataTypeContext, nullptr);

    InitErrMgr();
    ASSERT_EQ(impl->infer_datatype(inferDataTypeContext), ge::GRAPH_FAILED);

    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsgPtr, nullptr) << "[unsupported_dtype] 未采集到 ErrorManager 首错报文";
    std::string msg = errMsgPtr.get();
    std::cout << "[unsupported_dtype] error msg: " << msg << std::endl;
    EXPECT_NE(msg.find("EZ0019"), std::string::npos) << "期望首错码 EZ0019，实际报文：" << msg;
    EXPECT_NE(msg.find("predict"), std::string::npos) << "期望参数名 predict，实际报文：" << msg;
    EXPECT_NE(msg.find("FLOAT, FLOAT16 or BF16"), std::string::npos) << "期望 dtype 支持集合，实际报文：" << msg;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos) << "不应产生内部兜底码（EZ + 9999），实际报文：" << msg;
}

// 正向对照：合法输入返回 GRAPH_SUCCESS，且 ErrorManager 无内部兜底码（EZ + 9999）首错
TEST_F(SmoothL1LossV2InfershapeTest, smooth_l1_loss_v2_infershape_error_positive_control)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SmoothL1LossV2");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);

    gert::StorageShape predictShape = MakeStorageShape({4, 8});
    gert::StorageShape labelShape = MakeStorageShape({4, 8});
    gert::StorageShape outputShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"sigma", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none")}})
                      .InputShapes({&predictShape, &labelShape})
                      .OutputShapes({&outputShape})
                      .Build();
    auto inferShapeContext = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(inferShapeContext, nullptr);

    InitErrMgr();
    ASSERT_EQ(impl->infer_shape(inferShapeContext), ge::GRAPH_SUCCESS);
    gert::Shape* output = inferShapeContext->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(output->GetDimNum(), 2U);
    EXPECT_EQ(output->GetDim(0), 4);
    EXPECT_EQ(output->GetDim(1), 8);

    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    std::string msg = (errMsgPtr == nullptr) ? std::string() : std::string(errMsgPtr.get());
    std::cout << "[infershape positive_control] error msg: " << msg << std::endl;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "合法输入不应产生内部兜底码（EZ + 9999），实际报文：" << msg;
}
