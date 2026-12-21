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
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include <gmock/gmock.h>
#include "../../../../op_host/op_api/aclnn_dynamic_quant.h"
#include "../../../../op_host/op_api/aclnn_dynamic_quant_v4.h"
#include "../../../../../dynamic_quant_v2/op_host/op_api/aclnn_dynamic_quant_v2.h"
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

// 必选输入x为nullptr
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_null_x_fail_05)
{
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT((aclTensor*)nullptr, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// V2基础调用
TEST_F(l2_dynamic_quant_test, ascend910B2_dynamic_quant_v2_fp16_int8_testcase_01)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);

    auto ut = OP_API_UT(aclnnDynamicQuantV2, INPUT(x_desc, nullptr, nullptr, dstType),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// V4调用（pertoken下scale shape不匹配，触发参数校验）
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_v4_scale_shape_fail_01)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    float dstTypeMax = 0.0;

    auto ut = OP_API_UT(aclnnDynamicQuantV4, INPUT(x_desc, nullptr, nullptr, dstType, true, quantMode, dstTypeMax),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// V4调用：dstTypeMax 为 NaN 时应被参数校验拦截
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_v4_dst_type_max_nan)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    float dstTypeMax = std::numeric_limits<float>::quiet_NaN();

    auto ut = OP_API_UT(aclnnDynamicQuantV4, INPUT(x_desc, nullptr, nullptr, dstType, true, quantMode, dstTypeMax),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// int32输出y维度数与x不一致
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_bf16_int32_dimnum_fail_06)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 4, 4}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// int32输出y尾维不满足1/8约束
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_bf16_int32_lastdim_fail_07)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 5}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// int32输出y非尾维与x不一致
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_bf16_int32_perdim_fail_08)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({4, 4}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 必选输出yOut为nullptr
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_null_yout_fail_09)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT((aclTensor*)nullptr, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 必选输出scaleOut为nullptr
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_null_scaleout_fail_10)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, (aclTensor*)nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// x dtype不在支持列表
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_x_dtype_fail_11)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// smoothScales dtype不在支持列表
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_smooth_dtype_fail_12)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({32}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, smooth_desc), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// yOut dtype不在支持列表
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_y_dtype_fail_13)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// scaleOut dtype非FLOAT
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_scale_dtype_fail_14)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// x维度数为1（触发维度数下限校验上报）
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_x_dimnum_one_fail_15)
{
    TensorDesc x_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// x维度数为9（触发维度数上限校验上报）
TEST_F(l2_dynamic_quant_test, ascend950PR_9589_dynamic_quant_x_dimnum_nine_fail_16)
{
    TensorDesc x_desc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDynamicQuant, INPUT(x_desc, (aclTensor*)nullptr), OUTPUT(y_desc, scale_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
