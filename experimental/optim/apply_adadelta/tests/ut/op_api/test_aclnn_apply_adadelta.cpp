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
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_apply_adadelta.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

namespace {
struct InvalidAdadeltaScalarParam {
    const char* name;
    float lr;
    float rho;
    float eps;
};

class l2_apply_adadelta_test : public testing::Test {};

class ApplyAdadeltaInvalidScalarTest : public testing::TestWithParam<InvalidAdadeltaScalarParam> {};

TEST_F(l2_apply_adadelta_test, case_nullptr)
{
    auto var = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accum = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accumUpdate = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accumOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accumUpdateOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto lr = ScalarDesc(1.0f);
    auto rho = ScalarDesc(0.9f);
    auto eps = ScalarDesc(1e-6f);

    auto ut = OP_API_UT(aclnnApplyAdadelta, INPUT(nullptr, accum, accumUpdate, lr, rho, eps, grad),
                        OUTPUT(varOut, accumOut, accumUpdateOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_apply_adadelta_test, case_empty_tensor_valid_scalars)
{
    auto var = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accum = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accumUpdate = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accumOut = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accumUpdateOut = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto lr = ScalarDesc(0.0f);
    auto rho = ScalarDesc(0.9f);
    auto eps = ScalarDesc(1e-6f);

    auto ut = OP_API_UT(aclnnApplyAdadelta, INPUT(var, accum, accumUpdate, lr, rho, eps, grad),
                        OUTPUT(varOut, accumOut, accumUpdateOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_P(ApplyAdadeltaInvalidScalarTest, RejectsInvalidScalars)
{
    const auto& param = GetParam();
    auto var = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accum = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accumUpdate = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accumOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto accumUpdateOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto lr = ScalarDesc(param.lr);
    auto rho = ScalarDesc(param.rho);
    auto eps = ScalarDesc(param.eps);

    auto ut = OP_API_UT(aclnnApplyAdadelta, INPUT(var, accum, accumUpdate, lr, rho, eps, grad),
                        OUTPUT(varOut, accumOut, accumUpdateOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

INSTANTIATE_TEST_SUITE_P(
    ScalarValidation, ApplyAdadeltaInvalidScalarTest,
    testing::Values(InvalidAdadeltaScalarParam{"NegativeLr", -0.1f, 0.9f, 1e-6f},
                    InvalidAdadeltaScalarParam{"NanLr", std::numeric_limits<float>::quiet_NaN(), 0.9f, 1e-6f},
                    InvalidAdadeltaScalarParam{"ZeroEps", 1.0f, 0.9f, 0.0f},
                    InvalidAdadeltaScalarParam{"NegativeEps", 1.0f, 0.9f, -1e-6f},
                    InvalidAdadeltaScalarParam{"NanEps", 1.0f, 0.9f, std::numeric_limits<float>::quiet_NaN()},
                    InvalidAdadeltaScalarParam{"NegativeRho", 1.0f, -0.1f, 1e-6f},
                    InvalidAdadeltaScalarParam{"OneRho", 1.0f, 1.0f, 1e-6f},
                    InvalidAdadeltaScalarParam{"NanRho", 1.0f, std::numeric_limits<float>::quiet_NaN(), 1e-6f}),
    [](const testing::TestParamInfo<InvalidAdadeltaScalarParam>& info) { return info.param.name; });
} // namespace
