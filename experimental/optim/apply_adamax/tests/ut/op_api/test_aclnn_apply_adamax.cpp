/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <limits>

#include "gtest/gtest.h"

#include "../../../op_api/aclnn_apply_adamax.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

namespace {
class ApplyAdamaxNaNTest : public testing::Test {};

aclnnStatus RunApplyAdamax(float beta1Power, float lr, float beta1, float beta2, float epsilon)
{
    auto var = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto m = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto vOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto b1p = ScalarDesc(beta1Power);
    auto lrDesc = ScalarDesc(lr);
    auto b1 = ScalarDesc(beta1);
    auto b2 = ScalarDesc(beta2);
    auto eps = ScalarDesc(epsilon);
    auto ut = OP_API_UT(aclnnApplyAdamax, INPUT(var, m, v, b1p, lrDesc, b1, b2, eps, grad), OUTPUT(varOut, mOut, vOut));
    uint64_t ws = 0;
    return ut.TestGetWorkspaceSize(&ws);
}
} // namespace

TEST_F(ApplyAdamaxNaNTest, rejects_nan_scalars)
{
    EXPECT_EQ(RunApplyAdamax(0.9f, 0.001f, 0.9f, 0.999f, 1e-8f), ACLNN_SUCCESS);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(RunApplyAdamax(0.9f, 0.001f, 0.9f, 0.999f, nan), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunApplyAdamax(0.9f, nan, 0.9f, 0.999f, 1e-8f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunApplyAdamax(nan, 0.001f, 0.9f, 0.999f, 1e-8f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunApplyAdamax(0.9f, 0.001f, nan, 0.999f, 1e-8f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunApplyAdamax(0.9f, 0.001f, 0.9f, nan, 1e-8f), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(ApplyAdamaxNaNTest, rejects_infinite_scalars)
{
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(RunApplyAdamax(0.9f, inf, 0.9f, 0.999f, 1e-8f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunApplyAdamax(0.9f, -inf, 0.9f, 0.999f, 1e-8f), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunApplyAdamax(0.9f, 0.001f, 0.9f, 0.999f, inf), ACLNN_ERR_PARAM_INVALID);
}
