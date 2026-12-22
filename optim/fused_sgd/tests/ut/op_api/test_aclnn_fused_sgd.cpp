/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include <limits>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_fused_sgd.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;
using namespace std;

class l2_fused_sgd_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_fused_sgd_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_fused_sgd_test TearDown" << std::endl; }
};

namespace {
aclnnStatus GetFusedSgdWorkspaceStatus(float weightDecay, float momentum, float lr, float dampening,
                                       bool nesterov = false)
{
    vector<vector<int64_t>> selfDims = {{2, 2}, {1}};
    auto params = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grads = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto momentumBuffer = TensorDesc(selfDims[0], ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto paramsList = TensorListDesc({params});
    auto gradsList = TensorListDesc({grads});
    auto momentumList = TensorListDesc({momentumBuffer});
    auto ut = OP_API_UT(aclnnFusedSgd,
                        INPUT(paramsList, gradsList, momentumList, nullptr, weightDecay, momentum, lr, dampening,
                              nesterov, false, false),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}
} // namespace

TEST_F(l2_fused_sgd_test, fused_sgd_test_success)
{
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, 0.9f, 0.001f, 0.0f), ACLNN_SUCCESS);
}

TEST_F(l2_fused_sgd_test, fused_sgd_test_attr_nan)
{
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(nanVal, 0.9f, 0.001f, 0.0f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, nanVal, 0.001f, 0.0f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, 0.9f, nanVal, 0.0f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, 0.9f, 0.001f, nanVal), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, nanVal, 0.001f, 0.0f, true), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, 0.9f, 0.001f, nanVal, true), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_sgd_test, fused_sgd_test_attr_negative)
{
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(-0.1f, 0.9f, 0.001f, 0.0f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, -0.1f, 0.001f, 0.0f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, 0.9f, -0.1f, 0.0f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, 0.9f, 0.001f, -0.1f), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fused_sgd_test, fused_sgd_test_attr_inf)
{
    const float infVal = std::numeric_limits<float>::infinity();
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(infVal, 0.9f, 0.001f, 0.0f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, infVal, 0.001f, 0.0f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, 0.9f, infVal, 0.0f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(GetFusedSgdWorkspaceStatus(0.01f, 0.9f, 0.001f, infVal), ACLNN_ERR_PARAM_INVALID);
}
