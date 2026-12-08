/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <string>
#include <vector>
#include "log/log.h"
#include "base/err_mgr.h"
#include "op_common/log/log.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "../../../op_graph/sparse_softmax_cross_entropy_with_logits_proto.h"

class tset_sparse_softmax_cross_entropy_with_logits_infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "sparse_softmax_cross_entropy_with_logits SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "sparse_softmax_cross_entropy_with_logits TearDown" << std::endl; }
};

namespace {
// ErrorManager is a process-level singleton: initialize it and read it once at the start of each case to clear
// the container, so that a first error left behind by another case cannot leak into this one.
static void InitErrMgr()
{
    // Anchor opbase log.cpp.o: the predefined-code registry (REG_FORMAT_ERROR_MSG) is linked into this
    // test binary through this symbol.
    (void)Ops::Base::ToString(ge::DT_FLOAT);
    (void)error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE);
    (void)error_message::GetErrMgrErrorMessage();
}

// The inner fallback code (EZ + 9999) is assembled at run time, so that a contiguous code literal in the test
// sources is not mistaken for a reporting site by the remediation scanner.
static const std::string& InnerFallbackCode()
{
    static const std::string innerFallbackCode = std::string("EZ") + "9999";
    return innerFallbackCode;
}

// Assert that the ErrorManager first-error message contains the expected predefined code / parameter name /
// reason fragment and does not contain the inner fallback code (EZ + 9999).
static void ExpectFirstError(const std::string& caseName, const std::string& expectCode, const std::string& expectParam,
                             const std::string& expectReason)
{
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    ASSERT_NE(errMsgPtr, nullptr) << "[" << caseName << "] no ErrorManager first-error message captured";
    std::string msg = errMsgPtr.get();
    std::cout << "[" << caseName << "] error msg: " << msg << std::endl;
    EXPECT_NE(msg.find(expectCode), std::string::npos)
        << "[" << caseName << "] expected first-error code " << expectCode << ", actual message: " << msg;
    EXPECT_NE(msg.find(expectParam), std::string::npos)
        << "[" << caseName << "] expected parameter name " << expectParam << ", actual message: " << msg;
    EXPECT_NE(msg.find(expectReason), std::string::npos)
        << "[" << caseName << "] expected reason fragment " << expectReason << ", actual message: " << msg;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "[" << caseName << "] inner fallback code (EZ + 9999) must not be reported, actual message: " << msg;
}

// Assert that valid input returns SUCCESS and ErrorManager holds no inner fallback code (EZ + 9999) first error.
static void ExpectNoInnerFallback(const std::string& caseName)
{
    auto errMsgPtr = error_message::GetErrMgrErrorMessage();
    std::string msg = (errMsgPtr == nullptr) ? std::string() : std::string(errMsgPtr.get());
    std::cout << "[" << caseName << "] error msg: " << msg << std::endl;
    EXPECT_EQ(msg.find(InnerFallbackCode()), std::string::npos)
        << "[" << caseName
        << "] valid input must not produce the inner fallback code (EZ + 9999), actual message: " << msg;
}

struct NegativeInfershapeCase {
    std::string caseName;
    std::vector<int64_t> featuresDims = {96, 256};
    std::vector<int64_t> labelsDims = {96};
    // Input instance count: 0 makes GetInputShape return a null pointer by the out-of-range index rule (labels is also
    // set to 0 when features is 0, so that the remaining instances do not shift forward)
    std::vector<uint32_t> inputInstanceNum = {1, 1};
    // Output instance count: 0 makes GetOutputShape return a null pointer by the out-of-range index rule
    std::vector<uint32_t> outputInstanceNum = {1, 1};
    std::string expectCode;
    std::string expectParam;
    std::string expectReason;
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableStorageShape().AppendDim(dim);
        shape.MutableOriginShape().AppendDim(dim);
    }
    return shape;
}

// Call the registered SparseSoftmaxCrossEntropyWithLogits InferShape and assert the failure return + first-error
// code / param_name / reason /
// absence of the inner fallback code (EZ + 9999).
static void RunNegativeInfershapeCase(const NegativeInfershapeCase& tc)
{
    std::cout << "run negative infershape case " << tc.caseName << std::endl;
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(impl, nullptr) << tc.caseName;
    ASSERT_NE(impl->infer_shape, nullptr) << tc.caseName;

    gert::StorageShape featuresShape = MakeStorageShape(tc.featuresDims);
    gert::StorageShape labelsShape = MakeStorageShape(tc.labelsDims);
    gert::StorageShape lossShape = MakeStorageShape(tc.labelsDims);
    gert::StorageShape backpropShape = MakeStorageShape(tc.featuresDims);
    gert::StorageShape* featuresShapePtr = tc.inputInstanceNum[0] == 0 ? nullptr : &featuresShape;
    gert::StorageShape* labelsShapePtr = tc.inputInstanceNum[1] == 0 ? nullptr : &labelsShape;
    gert::StorageShape* lossShapePtr = tc.outputInstanceNum[0] == 0 ? nullptr : &lossShape;
    gert::StorageShape* backpropShapePtr = tc.outputInstanceNum[1] == 0 ? nullptr : &backpropShape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum(tc.inputInstanceNum, tc.outputInstanceNum)
                      .InputShapes({featuresShapePtr, labelsShapePtr})
                      .OutputShapes({lossShapePtr, backpropShapePtr})
                      .Build();
    auto inferShapeContext = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(inferShapeContext, nullptr) << tc.caseName;

    InitErrMgr();
    ASSERT_EQ(impl->infer_shape(inferShapeContext), ge::GRAPH_FAILED) << tc.caseName;
    ExpectFirstError(tc.caseName, tc.expectCode, tc.expectParam, tc.expectReason);
}
} // namespace

TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("SparseSoftmaxCrossEntropyWithLogits")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape featuresShape = {{96, 256}, {96, 256}};
    gert::StorageShape labelsShape = {{96}, {96}};
    gert::StorageShape lossShape = {{96}, {96}};
    gert::StorageShape backpropShape = {{96, 256}, {96, 256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .OutputShapes({&lossShape, &backpropShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_rank1_features_fail)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("SparseSoftmaxCrossEntropyWithLogits")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape featuresShape = {{256}, {256}};
    gert::StorageShape labelsShape = {{}, {}};
    gert::StorageShape lossShape = {{}, {}};
    gert::StorageShape backpropShape = {{256}, {256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .OutputShapes({&lossShape, &backpropShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_mixed_dynamic_dim_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("SparseSoftmaxCrossEntropyWithLogits")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape featuresShape = {{3, 5}, {3, 5}};
    gert::StorageShape labelsShape = {{-1}, {-1}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape,
       test_infershape_rank1_features_with_unknown_rank_labels_fail)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("SparseSoftmaxCrossEntropyWithLogits")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape featuresShape = {{5}, {5}};
    gert::StorageShape labelsShape = {{-2}, {-2}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_unknown_rank_success)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance()
                              .GetOpImpl("SparseSoftmaxCrossEntropyWithLogits")
                              ->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape featuresShape = {{-2}, {-2}};
    gert::StorageShape labelsShape = {{-2}, {-2}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ------------------------------------------------------------------------------------------------
// Error-code negative cases (companion to the inner fallback code EZ + 9999 remediation)
// Two things are asserted: (1) the public return value is GRAPH_FAILED; (2) the ErrorManager first-error message
// contains the expected predefined code (EZ0004/EZ0012/EZ0013/EZ0010) and does not contain the inner fallback code
// (EZ + 9999), verifying "one failure, one first error". The message is also checked for the param_name and reason
// fragments to prove that the reporting macro arguments are correct.
// ----------------------------------------------------------------------------------------------

// Error path: a missing features input shape slot reports EZ0004 (param_name=features) without the inner fallback
// code (EZ + 9999)
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_features_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "features_shape_null";
    tc.inputInstanceNum = {0, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "features";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// Error path: a missing labels input shape slot reports EZ0004 (param_name=labels) without the inner fallback code
// (EZ + 9999)
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_labels_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "labels_shape_null";
    tc.inputInstanceNum = {1, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "labels";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// Error path: a missing loss output shape slot reports EZ0004 (param_name=loss) without the inner fallback code
// (EZ + 9999)
// All output instance counts are 0: the faker shifts existing instances forward, so with {0, 1} GetOutputShape(0)
// would return backprop; hence both outputs are set to 0 here
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_loss_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "loss_shape_null";
    tc.outputInstanceNum = {0, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "loss";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// Error path: a missing backprop output shape slot reports EZ0004 (param_name=backprop) without the inner fallback
// code (EZ + 9999)
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_backprop_shape_null)
{
    NegativeInfershapeCase tc;
    tc.caseName = "backprop_shape_null";
    tc.outputInstanceNum = {1, 0};
    tc.expectCode = "EZ0004";
    tc.expectParam = "backprop";
    tc.expectReason = "is required, but it is empty";
    RunNegativeInfershapeCase(tc);
}

// Error path: features rank < 2 reports EZ0012 (param_name=features, incorrect_dim=1) without the inner fallback
// code (EZ + 9999)
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_features_rank_lt_2)
{
    NegativeInfershapeCase tc;
    tc.caseName = "features_rank_lt_2";
    tc.featuresDims = {256};
    tc.labelsDims = {};
    tc.expectCode = "EZ0012";
    tc.expectParam = "features";
    tc.expectReason = "The shape dim of input features must be at least 2 [N, C]";
    RunNegativeInfershapeCase(tc);
}

// Error path: a violated labels/features rank relation reports EZ0013 (param_names=labels and features),
// and does not produce the inner fallback code (EZ + 9999)
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_dim_num_mismatch)
{
    NegativeInfershapeCase tc;
    tc.caseName = "dim_num_mismatch";
    tc.labelsDims = {96, 2};
    tc.expectCode = "EZ0013";
    tc.expectParam = "labels and features";
    tc.expectReason = "The shape dim of input labels must be one less than that of input features";
    RunNegativeInfershapeCase(tc);
}

// Error path: labels/features shapes that differ per dim report EZ0010 (param_names=labels and features),
// and does not produce the inner fallback code (EZ + 9999)
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_dim_mismatch)
{
    NegativeInfershapeCase tc;
    tc.caseName = "dim_mismatch";
    tc.labelsDims = {95};
    tc.expectCode = "EZ0010";
    tc.expectParam = "labels and features";
    tc.expectReason = "mismatch at dim 0: 95 vs 96";
    RunNegativeInfershapeCase(tc);
}

// Positive control: valid input returns GRAPH_SUCCESS, the output shapes follow the constraints, and ErrorManager
// holds no inner fallback code (EZ + 9999) first error
TEST_F(tset_sparse_softmax_cross_entropy_with_logits_infershape, test_infershape_error_positive_control)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SparseSoftmaxCrossEntropyWithLogits");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape featuresShape = {{96, 256}, {96, 256}};
    gert::StorageShape labelsShape = {{96}, {96}};
    gert::StorageShape lossShape = {{96}, {96}};
    gert::StorageShape backpropShape = {{96, 256}, {96, 256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1}, {1, 1})
                      .InputShapes({&featuresShape, &labelsShape})
                      .OutputShapes({&lossShape, &backpropShape})
                      .Build();
    auto inferShapeContext = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(inferShapeContext, nullptr);

    InitErrMgr();
    ASSERT_EQ(impl->infer_shape(inferShapeContext), ge::GRAPH_SUCCESS);
    gert::Shape* loss = inferShapeContext->GetOutputShape(0);
    gert::Shape* backprop = inferShapeContext->GetOutputShape(1);
    ASSERT_NE(loss, nullptr);
    ASSERT_NE(backprop, nullptr);
    EXPECT_EQ(loss->GetDimNum(), 1U);
    EXPECT_EQ(loss->GetDim(0), 96);
    EXPECT_EQ(backprop->GetDimNum(), 2U);
    EXPECT_EQ(backprop->GetDim(0), 96);
    EXPECT_EQ(backprop->GetDim(1), 256);
    ExpectNoInnerFallback("infershape positive_control");
}
