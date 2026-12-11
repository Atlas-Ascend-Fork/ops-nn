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
#include "../../../../op_host/op_api/aclnn_dynamic_quant_v3.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_dynamic_quant_v3_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_dynamic_quant_v3_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_dynamic_quant_v3_test TearDown" << endl; }
};

TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_bf16_int8_fail_01)
{
    // isSymmetrical + offset not nullptr
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({2, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, offset_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER);
}

TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_bf16_int8_02)
{
    // group_index shape invalid
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({2, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = false;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, offset_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER);
}

TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_bf16_int8_03)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertensor";
    bool isSymmetrical = false;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, offset_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER);
}

TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_bf16_int8_fail_04)
{
    // isSymmetrical is true and offset is not nullptr
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({16}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "perchannel";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, offset_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER);
}

TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_bf16_int8_05)
{
    // isSymmetrical is true and offset is nullptr
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({16}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "perchannel";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER);
}

TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_bf16_int8_shape_fail_06)
{
    // y shape is not equal to x shape
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({16}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({32, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "perchannel";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER);
}

TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_bf16_int8_type_fail_07)
{
    // y type is not supported
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({16}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_BF16);
    const char* quantMode = "perchannel";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER);
}

TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_bf16_int8_without_smooth_08)
{
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "perchannel";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER);
}

// pertensor下scale维度数不为1
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_pertensor_scale_dimnum_fail_09)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertensor";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// pertensor下scale首维不为1
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_pertensor_scale_dim_fail_10)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertensor";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// perchannel下scale前缀维度与x不匹配
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_perchannel_scale_prefix_fail_11)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({2, 4, 8}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({2, 4, 8}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({3, 4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "perchannel";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// perchannel下scale尾维与x尾维不一致
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_perchannel_scale_lastdim_fail_12)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({2, 4, 8}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({2, 4, 8}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "perchannel";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// quantMode非法
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_invalid_quantmode_fail_13)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "invalid_mode";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// isSymmetrical=true时offset非空
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_symmetry_with_offset_fail_14)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, offset_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// isSymmetrical=false时offset为nullptr
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_no_symmetry_no_offset_fail_15)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = false;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// perchannel模式下groupIndex非空
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_perchannel_with_groupindex_fail_16)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "perchannel";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// groupIndex提供时smoothScales为nullptr
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_groupindex_smooth_null_fail_17)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// groupIndex维度数不为1
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_groupindex_dimnum_fail_18)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({2, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// groupIndex提供时smoothScales维度数不为2
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_smooth_dimnum_fail_19)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// smoothScales首维与groupIndex首维不一致
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_expertnum_mismatch_fail_20)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({2, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// expert num超过1024
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_expertnum_exceed_fail_21)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({2000, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({2000}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// groupIndex提供时smoothScales尾维与x尾维不一致
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_smooth_lastdim_fail_22)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({2, 33}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// x非空时expert num小于1
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_expertnum_zero_fail_23)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({0, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({0}, ACL_INT32, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// perchannel下smoothScales尾维与x倒数第二维不一致
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_perchannel_smooth_lastdim_fail_24)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({2, 4, 8}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({5}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({2, 4, 8}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "perchannel";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// groupIndex dtype不在支持列表
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_groupindex_dtype_fail_25)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc smooth_desc = TensorDesc({2, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc moe_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = true;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, smooth_desc, moe_desc, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// offsetOut dtype非FLOAT
TEST_F(l2_dynamic_quant_v3_test, ascend950PR_9589_dynamic_quant_v3_offset_dtype_fail_26)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    TensorDesc x_desc = TensorDesc({16, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc y_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    TensorDesc scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({16}, ACL_BF16, ACL_FORMAT_ND);
    int64_t dstType = static_cast<int32_t>(ACL_INT8);
    const char* quantMode = "pertoken";
    bool isSymmetrical = false;

    auto ut = OP_API_UT(aclnnDynamicQuantV3, INPUT(x_desc, nullptr, nullptr, dstType, isSymmetrical, quantMode),
                        OUTPUT(y_desc, scale_desc, offset_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
