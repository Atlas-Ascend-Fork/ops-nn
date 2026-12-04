/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../../op_host/op_api/aclnn_scaled_masked_softmax.h"

#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;
using namespace std;

class l2_scaled_masked_softmax_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", true);
        setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", true);
        cout << "scaled_masked_softmax_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        unsetenv("ASCEND_SLOG_PRINT_TO_STDOUT");
        unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
        cout << "scaled_masked_softmax_test TearDown" << endl;
    }
};

static aclnnStatus RunGetWorkspace(const TensorDesc& xTensor, const TensorDesc& maskTensor, const TensorDesc& outTensor,
                                   double scale = 1.0, bool fixTriu = false)
{
    auto ut = OP_API_UT(aclnnScaledMaskedSoftmax, INPUT(xTensor, maskTensor, scale, fixTriu), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    return ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
}

TEST_F(l2_scaled_masked_softmax_test, Ascend910B_aclnnScaledMaskedSoftmax_dimNum_not_4)
{
    auto xTensor = TensorDesc({1, 2, 2, 128, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({1, 2, 2, 128, 128}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({1, 2, 2, 128, 128}, ACL_BF16, ACL_FORMAT_ND);
    double scale = 0.8;
    bool fixTriu = false;
    auto ut = OP_API_UT(aclnnScaledMaskedSoftmax, INPUT(xTensor, maskTensor, scale, fixTriu), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scaled_masked_softmax_test, Ascend910B_aclnnScaledMaskedSoftmax_dim4_out_of_range)
{
    auto xTensor = TensorDesc({2, 2, 128, 5000}, ACL_BF16, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({1, 2, 128, 5000}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({2, 2, 128, 5000}, ACL_BF16, ACL_FORMAT_ND);
    double scale = 0.8;
    bool fixTriu = false;
    auto ut = OP_API_UT(aclnnScaledMaskedSoftmax, INPUT(xTensor, maskTensor, scale, fixTriu), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scaled_masked_softmax_test, Ascend910B_aclnnScaledMaskedSoftmax_broadcast_failed)
{
    auto xTensor = TensorDesc({2, 4, 128, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({1, 2, 128, 128}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({2, 2, 128, 128}, ACL_BF16, ACL_FORMAT_ND);
    double scale = 0.8;
    bool fixTriu = false;
    auto ut = OP_API_UT(aclnnScaledMaskedSoftmax, INPUT(xTensor, maskTensor, scale, fixTriu), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scaled_masked_softmax_test, Ascend910B_aclnnScaledMaskedSoftmax_null_x)
{
    auto maskTensor = TensorDesc({1, 2, 4, 128}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({1, 2, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    double scale = 1.0;
    bool fixTriu = false;
    auto ut = OP_API_UT(aclnnScaledMaskedSoftmax, INPUT((aclTensor*)nullptr, maskTensor, scale, fixTriu),
                        OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_scaled_masked_softmax_test, Ascend910B_aclnnScaledMaskedSoftmax_null_mask)
{
    auto xTensor = TensorDesc({1, 2, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({1, 2, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    double scale = 1.0;
    bool fixTriu = false;
    auto ut = OP_API_UT(aclnnScaledMaskedSoftmax, INPUT(xTensor, (aclTensor*)nullptr, scale, fixTriu),
                        OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_scaled_masked_softmax_test, Ascend910B_aclnnScaledMaskedSoftmax_null_y)
{
    auto xTensor = TensorDesc({1, 2, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({1, 2, 4, 128}, ACL_BOOL, ACL_FORMAT_ND);
    double scale = 1.0;
    bool fixTriu = false;
    auto ut = OP_API_UT(aclnnScaledMaskedSoftmax, INPUT(xTensor, maskTensor, scale, fixTriu),
                        OUTPUT((aclTensor*)nullptr));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(&workspaceSize, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_scaled_masked_softmax_test, Ascend910B_aclnnScaledMaskedSoftmax_null_workspaceSize)
{
    auto xTensor = TensorDesc({1, 2, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({1, 2, 4, 128}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({1, 2, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    double scale = 1.0;
    bool fixTriu = false;
    auto ut = OP_API_UT(aclnnScaledMaskedSoftmax, INPUT(xTensor, maskTensor, scale, fixTriu), OUTPUT(outTensor));

    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = ut.TestGetWorkspaceSizeWithNNopbaseInner(nullptr, executor);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_scaled_masked_softmax_test, issue7123_y_last_dim_shorter_than_x)
{
    auto xTensor = TensorDesc({1, 1, 1, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({1, 1, 1, 8}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({1, 1, 1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunGetWorkspace(xTensor, maskTensor, outTensor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scaled_masked_softmax_test, issue7123_y_last_dim_longer_than_x)
{
    auto xTensor = TensorDesc({1, 1, 1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({1, 1, 1, 4}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({1, 1, 1, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunGetWorkspace(xTensor, maskTensor, outTensor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scaled_masked_softmax_test, issue7123_y_batch_mismatch)
{
    auto xTensor = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({2, 2, 2, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({1, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunGetWorkspace(xTensor, maskTensor, outTensor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scaled_masked_softmax_test, issue7123_y_not_contiguous)
{
    auto xTensor = TensorDesc({1, 1, 1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({1, 1, 1, 4}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({1, 1, 1, 4}, ACL_FLOAT, ACL_FORMAT_ND, {4, 4, 4, 2}, 0, {1, 1, 1, 8});
    EXPECT_EQ(RunGetWorkspace(xTensor, maskTensor, outTensor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scaled_masked_softmax_test, issue7123_y_transposed_stride)
{
    auto xTensor = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({2, 2, 2, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2, 4, 8}, 0, {2, 2, 2, 2});
    EXPECT_EQ(RunGetWorkspace(xTensor, maskTensor, outTensor), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_scaled_masked_softmax_test, aclnnScaledMaskedSoftmax_fixed_triu_mask_true)
{
    auto xTensor = TensorDesc({1, 2, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto maskTensor = TensorDesc({1, 2, 4, 128}, ACL_BOOL, ACL_FORMAT_ND);
    auto outTensor = TensorDesc({1, 2, 4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    EXPECT_EQ(RunGetWorkspace(xTensor, maskTensor, outTensor, 1.0, true), ACLNN_ERR_PARAM_INVALID);
}
