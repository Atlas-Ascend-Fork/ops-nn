/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "gtest/gtest.h"
#include <array>
#include <vector>

#include "../../../../op_api/aclnn_soft_margin_loss.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

#include <unistd.h>

using namespace op;
using namespace std;

class l2_soft_margin_loss_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "soft_margin_loss_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "soft_margin_loss_test TearDown" << std::endl; }
};

// input nullptr
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_self_nullptr)
{
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(nullptr, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// target nullptr
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_target_nullptr)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, nullptr, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// out nullptr
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_out_nullptr)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(nullptr));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// dtype float32
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_float32)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // ut.TestPrecision();
}

// dtype double
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_double)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_DOUBLE, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 2}, ACL_DOUBLE, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// dtype bfloat16
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_bfloat16)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_BF16, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 2}, ACL_BF16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// empty tensor, reduction none
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_self_empty_none)
{
    auto selfDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // ut.TestPrecision();
}

// empty tensor, reduction mean
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_self_empty_mean)
{
    auto selfDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 1;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // ut.TestPrecision();
}

// empty tensor, reduction sum
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_self_empty_sum)
{
    auto selfDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 2;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // ut.TestPrecision();
}

// reduction none
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_reduction_none)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // ut.TestPrecision();
}

// reduction mean
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_reduction_mean)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 1;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // ut.TestPrecision();
}

// reduction sum
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_reduction_sum)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 2;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // ut.TestPrecision();
}

// reduction other(3)
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_reduction_3)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 3;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    // ut.TestPrecision();
}

// reduction other(-4)
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_reduction_negative_4)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = -4;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    // ut.TestPrecision();
}

// target broadcast: target {2,1} 广播到 {2,2}
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_target_broadcast)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1});
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // ut.TestPrecision();
}

// target broadcast with scalar reductions: target {2,1} 广播到 self {2,2}
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_target_broadcast_reduce)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1});
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    for (int64_t reduction : {1, 2}) {
        auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    }
}

// target broadcast larger than self must be rejected, matching PyTorch semantics
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_self_broadcast)
{
    auto selfDesc = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// not contiguous: self 非连续（stride {1,2}），接口内部先做 Contiguous
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_not_contiguous)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1, -1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // ut.TestPrecision();
}

// scalar input: 0 维输入同样支持，reduction='none' 时输出同为 0 维
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_scalar_input)
{
    auto selfDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{0.5});
    auto targetDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1});
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // ut.TestPrecision();
}

// shape 9d
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_shape_9d)
{
    auto selfDesc = TensorDesc({2, 2, 3, 2, 2, 3, 2, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2, 3, 2, 2, 3, 2, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                          .Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 2, 3, 2, 2, 3, 2, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// dtype self float16 target float32
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_float16_float32)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// dtype bfloat16
TEST_F(l2_soft_margin_loss_test, ascend910B2_soft_margin_loss_bfloat16)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_BF16, ACL_FORMAT_ND).Value(vector<float>{-1, 1, 1, -1});
    auto outDesc = TensorDesc({2, 2}, ACL_BF16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// target broadcast larger than self: target {3,2,2} would expand self {2,2} to {3,2,2}
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_target_larger_broadcast_none)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outDesc = TensorDesc({3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// target broadcast larger than self with scalar reductions must also be rejected
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_target_larger_broadcast_reduce)
{
    auto selfDesc = TensorDesc({2, 2}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({3, 2, 2}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outDesc = TensorDesc({}, ACL_BF16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    for (int64_t reduction : {1, 2}) {
        auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

// self broadcast larger than target with mean/sum reductions
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_self_larger_broadcast_reduce)
{
    auto selfDesc = TensorDesc({3, 2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outDesc = TensorDesc({}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    for (int64_t reduction : {1, 2}) {
        auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    }
}

// empty self with target broadcastable to self: output is empty with workspace 0
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_empty_broadcast_none)
{
    auto selfDesc = TensorDesc({2, 0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto targetDesc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outDesc = TensorDesc({2, 0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t reduction = 0;

    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
    uint64_t workspaceSize = 123;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

// empty self with scalar reduction: mean returns NAN and sum returns 0
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_empty_broadcast_reduce)
{
    auto selfDesc = TensorDesc({2, 0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto targetDesc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    for (int64_t reduction : {1, 2}) {
        auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
        uint64_t workspaceSize = 123;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    }
}

// empty target that would expand self is still rejected before the empty shortcut
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_empty_target_larger_rejected)
{
    auto selfDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetDesc = TensorDesc({2, 0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, 0), OUTPUT(outDesc));
    uint64_t workspaceSize = 123;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    auto scalarOut = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    for (int64_t reduction : {1, 2}) {
        auto reduceUt = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(scalarOut));
        EXPECT_EQ(reduceUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

// zero-size broadcast direction follows PyTorch: (0,) <- (1,) is valid, (1,) <- (0,) is not
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_zero_size_broadcast_direction)
{
    auto selfDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto targetDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, 0), OUTPUT(outDesc));
    uint64_t workspaceSize = 123;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);

    auto selfNonEmpty = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto targetEmpty = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expandUt = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfNonEmpty, targetEmpty, 0), OUTPUT(outDesc));
    EXPECT_EQ(expandUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// empty result still validates all parameters before short-circuiting
TEST_F(l2_soft_margin_loss_test, soft_margin_loss_empty_broadcast_preserves_parameter_validation)
{
    auto selfDesc = TensorDesc({2, 0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto targetDesc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outDesc = TensorDesc({2, 0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    for (int64_t reduction : {-1, 3}) {
        auto ut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, reduction), OUTPUT(outDesc));
        uint64_t workspaceSize = 123;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
    int64_t validReduction = 0;
    auto wrongOut = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto invalidOut = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, targetDesc, validReduction), OUTPUT(wrongOut));
    uint64_t workspaceSize = 123;
    EXPECT_EQ(invalidOut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto incompatibleSelf = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto invalidBroadcast = OP_API_UT(aclnnSoftMarginLoss, INPUT(incompatibleSelf, targetDesc, validReduction),
                                      OUTPUT(outDesc));
    EXPECT_EQ(invalidBroadcast.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto badSelf = TensorDesc({2, 0, 3}, ACL_INT32, ACL_FORMAT_ND);
    auto invalidDtype = OP_API_UT(aclnnSoftMarginLoss, INPUT(badSelf, targetDesc, validReduction), OUTPUT(outDesc));
    EXPECT_EQ(invalidDtype.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto nullSelf = OP_API_UT(aclnnSoftMarginLoss, INPUT(nullptr, targetDesc, validReduction), OUTPUT(outDesc));
    EXPECT_EQ(nullSelf.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
    auto nullTarget = OP_API_UT(aclnnSoftMarginLoss, INPUT(selfDesc, nullptr, validReduction), OUTPUT(outDesc));
    EXPECT_EQ(nullTarget.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}
