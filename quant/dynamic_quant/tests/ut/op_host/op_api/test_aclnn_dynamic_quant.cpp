/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <float.h>

#include <array>
#include <vector>

#include "gtest/gtest.h"
#include <gmock/gmock.h>
#include "../../../../op_host/op_api/aclnn_dynamic_quant.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

// IFA aclnn ut for 910b has error in UT environment. Deleted.
class l2_dynamic_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_dynamic_quant_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_dynamic_quant_test TearDown" << endl; }
};

TEST_F(l2_dynamic_quant_test, ascend910B2_dynamic_quant_fp16)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, smooth_desc), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_dynamic_quant_test, ascend910B2_dynamic_quant_bf16)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, smooth_desc), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

// TEST_F(l2_dynamic_quant_test, case_for_fault_injection_01)
// {
//     (void)setenv("FOR_FAULT_INJECTION", "1", 1);
//     TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc smooth_desc = TensorDesc({32}, ACL_BF16, ACL_FORMAT_ND);
//     TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
//     TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

//     auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, smooth_desc), OUTPUT(y_desc, scale_desc));
//     uint64_t workspace_size = 0;
//     aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
// }

TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_fp16_int8_testcase_01)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, smooth_desc), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_dynamic_quant_test, ascend310P3_dynamic_quant_fp16_int8_testcase_01)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, smooth_desc), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

// 910D平台测试 bf16进 int4出
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_bf16_int4_testcase_fail_01)
{
    TensorDesc x_desc = TensorDesc({16, 31}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({31}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 31}, ACL_INT4, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, smooth_desc), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 910D平台测试 bf16进 int32出
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_bf16_int32_testcase_03)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 4}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, smooth_desc), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// x为空而scale非空(pertoken下x=[M,0]时scale=[M])，scale应回填0
TEST_F(l2_dynamic_quant_test, ascend910B2_dynamic_quant_fp16_empty_x_scale_not_empty)
{
    TensorDesc x_desc = TensorDesc({2, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({2, 0}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// x/y/scale全为空，维持早退返回成功
TEST_F(l2_dynamic_quant_test, ascend910B2_dynamic_quant_fp16_all_empty)
{
    TensorDesc x_desc = TensorDesc({0, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({0, 4}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// pertoken下scale shape与x前N-1维不一致（issue #808 定位日志场景）
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_fp16_int8_scale_shape_fail_02)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// y shape与x不一致
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_fp16_int8_y_shape_fail_03)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({4, 8}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// smooth_scales dtype与x不一致
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_bf16_smooth_dtype_fail_04)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, smooth_desc), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
