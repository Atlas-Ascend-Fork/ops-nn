/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include <array>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_ada_layer_norm.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_ada_layer_norm_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_ada_layer_norm_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "l2_ada_layer_norm_test TearDown" << endl; }

public:
    void CommonTest(const vector<int64_t>& xShape, const vector<int64_t>& scaleShape,
                    const vector<int64_t>& weightShape, const vector<int64_t>& outShape, aclDataType dtype,
                    aclnnStatus expectRet)
    {
        auto x = TensorDesc(xShape, dtype, ACL_FORMAT_NCL);
        auto scale = TensorDesc(scaleShape, dtype, ACL_FORMAT_ND);
        auto shift = TensorDesc(scaleShape, dtype, ACL_FORMAT_ND);
        auto weight = TensorDesc(weightShape, dtype, ACL_FORMAT_ND);
        auto bias = TensorDesc(weightShape, dtype, ACL_FORMAT_ND);
        auto out = TensorDesc(outShape, dtype, ACL_FORMAT_NCL);
        uint64_t workspace_size = 0;
        auto ut = OP_API_UT(aclnnAdaLayerNorm, INPUT(x, scale, shift, weight, bias, 0.00001), OUTPUT(out));
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);

        EXPECT_EQ(aclRet, expectRet);
    }
};

TEST_F(l2_ada_layer_norm_test, ascend910B2_success)
{
    // data type cases
    CommonTest({4, 16, 128}, {4, 128}, {128}, {4, 16, 128}, ACL_FLOAT, ACLNN_SUCCESS);
    CommonTest({4, 16, 128}, {4, 128}, {128}, {4, 16, 128}, ACL_FLOAT16, ACLNN_SUCCESS);
    CommonTest({4, 16, 128}, {4, 128}, {128}, {4, 16, 128}, ACL_BF16, ACLNN_SUCCESS);
}

TEST_F(l2_ada_layer_norm_test, ascend910B2_param_invalid)
{
    // H = 0
    CommonTest({4, 16, 0}, {4, 128}, {128}, {4, 16, 128}, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    // invalid dtype
    CommonTest({4, 16, 128}, {4, 128}, {128}, {4, 16, 128}, ACL_DOUBLE, ACLNN_ERR_PARAM_INVALID);
    // invalid shape
    CommonTest({4, 16, 128}, {16, 128}, {128}, {4, 16, 128}, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    CommonTest({4, 16, 128}, {4, 128}, {512}, {4, 16, 128}, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    CommonTest({4, 16, 128}, {4, 128}, {128}, {4, 4, 128}, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ada_layer_norm_test, ascend910B2_param_invalid_rank)
{
    // rank=1, less than min 2
    CommonTest({128}, {128}, {128}, {128}, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    // rank=9, greater than max 8
    CommonTest({1, 1, 1, 1, 1, 1, 1, 1, 128}, {128}, {128}, {1, 1, 1, 1, 1, 1, 1, 1, 128}, ACL_FLOAT,
               ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ada_layer_norm_test, ascend910B2_param_invalid_dtype_mismatch)
{
    // x=FLOAT, scale/shift=FLOAT16, dtype mismatch
    auto x = TensorDesc({4, 16, 128}, ACL_FLOAT, ACL_FORMAT_NCL);
    auto scale = TensorDesc({4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto shift = TensorDesc({4, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto weight = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto bias = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({4, 16, 128}, ACL_FLOAT, ACL_FORMAT_NCL);
    uint64_t workspace_size = 0;
    auto ut = OP_API_UT(aclnnAdaLayerNorm, INPUT(x, scale, shift, weight, bias, 0.00001), OUTPUT(out));
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_ada_layer_norm_test, ascend910B2_param_nullptr)
{
    // 必选入参/出参为空指针: 校验走 CheckNotNull, 上报 EZ0004(注册项含可执行 Solution)
    auto x = TensorDesc({4, 16, 128}, ACL_FLOAT, ACL_FORMAT_NCL);
    auto scale = TensorDesc({4, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto shift = TensorDesc({4, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto weight = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto bias = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({4, 16, 128}, ACL_FLOAT, ACL_FORMAT_NCL);
    uint64_t workspace_size = 0;

    // x nullptr
    auto ut1 = OP_API_UT(aclnnAdaLayerNorm, INPUT((aclTensor*)nullptr, scale, shift, weight, bias, 0.00001),
                         OUTPUT(out));
    EXPECT_EQ(ut1.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);

    // scale nullptr
    auto ut2 = OP_API_UT(aclnnAdaLayerNorm, INPUT(x, (aclTensor*)nullptr, shift, weight, bias, 0.00001), OUTPUT(out));
    EXPECT_EQ(ut2.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);

    // shift nullptr
    auto ut3 = OP_API_UT(aclnnAdaLayerNorm, INPUT(x, scale, (aclTensor*)nullptr, weight, bias, 0.00001), OUTPUT(out));
    EXPECT_EQ(ut3.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);

    // out nullptr
    auto ut4 = OP_API_UT(aclnnAdaLayerNorm, INPUT(x, scale, shift, weight, bias, 0.00001), OUTPUT((aclTensor*)nullptr));
    EXPECT_EQ(ut4.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}
