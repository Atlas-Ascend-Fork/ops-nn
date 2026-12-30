/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_fused_matmul.h"
#include "op_api/op_api_def_nn.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace std;
using namespace op;

class l2_fusedmatmul_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_fusedmatmul_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "l2_fusedmatmul_test TearDown" << endl; }
};

TEST_F(l2_fusedmatmul_test, dav3510_test_middle_shape_fp16)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc c_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, c_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_mixed_scalar_dtype)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 10}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 10, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({2, 3, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 4}, ACL_BF16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(2.0F, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(3.0F, ACL_FLOAT16);
    int8_t cubeMathType = op::USE_HF32;
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", cubeMathType),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_bf16_keep_dtype_valid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({3, 10}, ACL_BF16, ACL_FORMAT_ND, {1, 3}, 0, {10, 3});
    TensorDesc x2_desc = TensorDesc({10, 4}, ACL_BF16, ACL_FORMAT_ND, {1, 10}, 0, {4, 10});
    TensorDesc x3_desc = TensorDesc({3, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3, 4}, ACL_BF16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(2.0F, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(3.0F, ACL_FLOAT);
    int8_t cubeMathType = op::KEEP_DTYPE;
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", cubeMathType),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_fp16_fp32_add_valid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 10}, ACL_FLOAT16, ACL_FORMAT_ND, {30, 1, 3}, 0, {2, 10, 3});
    TensorDesc x2_desc = TensorDesc({2, 10, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({2, 3, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(2.0F, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(3.0F, ACL_FLOAT);
    int8_t cubeMathType = op::USE_FP32_ADD;
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", cubeMathType),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_fp32_hf32)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 10}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 10, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(2.0F, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(3.0F, ACL_FLOAT);
    int8_t cubeMathType = op::USE_HF32;
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", cubeMathType),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_fp32_keep_dtype_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 10}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 10, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(2.0F, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(3.0F, ACL_FLOAT);
    int8_t cubeMathType = op::KEEP_DTYPE;
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", cubeMathType),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_hf32_bias)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({128, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({512, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({128, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    int8_t cubeMathType = op::USE_HF32;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_hf32_relu)
{
    TensorDesc x1_desc = TensorDesc({128, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({512, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({128, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    int8_t cubeMathType = op::USE_HF32;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_f32_relu)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({128, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({512, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({128, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    int8_t cubeMathType = op::KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_bias_f16_f32)
{
    TensorDesc x1_desc = TensorDesc({128, 512}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({512, 512}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({128, 512}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_bmm_bias_3d_failed_before_split)
{
    TensorDesc x1_desc = TensorDesc({1, 4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({1, 4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, x3_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_mm_k_zero_add_bias_failed_before_split)
{
    TensorDesc x1_desc = TensorDesc({8, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({8, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({8, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, x3_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_bmm_k_zero_mul_bias_failed_before_split)
{
    TensorDesc x1_desc = TensorDesc({3, 8, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({3, 0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({3, 8, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3, 8, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, x3_desc, "mul", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_bmm_k_zero_add_without_bias_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({3, 8, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({3, 0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({3, 8, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3, 8, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}
TEST_F(l2_fusedmatmul_test, dav3510_test_middle_shape_fp16_failed_1)
{
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc c_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 7;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, c_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_internal_cube_math_type_rejected)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = op::FP16FP32_KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_not_support_bias)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc c_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, c_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_middle_shape_fp16_failed_3)
{
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc c_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, c_desc, "notsupport", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_batch_add_mul_x1_x2_broadcast_failed)
{
    TensorDesc x1_desc = TensorDesc({1, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    for (const char* fusedOpType : {"add", "mul"}) {
        auto ut = OP_API_UT(aclnnFusedMatmul,
                            INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, fusedOpType, cubeMathType),
                            OUTPUT(out_desc));
        uint64_t workspace_size = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
        EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_fusedmatmul_test, dav3510_test_batch_16cast32_x1_x2_broadcast_failed)
{
    TensorDesc x1_desc = TensorDesc({1, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "16cast32", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_batch_y_broadcast_failed)
{
    TensorDesc x1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_batch_add_x3_batch_broadcast_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc c_desc = TensorDesc({1, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, c_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_batch_mul_x3_matrix_broadcast_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc c_desc = TensorDesc({16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, c_desc, "mul", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_batch_add_x3_partial_batch_failed)
{
    TensorDesc x1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc c_desc = TensorDesc({2, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, c_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_batch_add_x3_m_broadcast_failed)
{
    TensorDesc x1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc c_desc = TensorDesc({4, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, c_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_batch_add_x3_n_broadcast_failed)
{
    TensorDesc x1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc c_desc = TensorDesc({4, 16, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, c_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_batch_shape_failed)
{
    TensorDesc x1_desc = TensorDesc({1, 4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "gelu_erf", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_erf_fp16_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "gelu_erf", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_tanh_fp16_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "gelu_tanh", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_erf_bias_fp16_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "gelu_erf", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_tanh_bias_bf16_fp32_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_BF16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "gelu_tanh", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_erf_fp16_bias_bf16_2d_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1, 64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "gelu_erf", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_erf_fp16_bias_fp32_2d_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "gelu_erf", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_tanh_bf16_bias_bf16_2d_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1, 64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_BF16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "gelu_tanh", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_tanh_bf16_bias_fp32_2d_v2_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_BF16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmulV2,
                        INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, (aclScalar*)nullptr,
                              (aclScalar*)nullptr, "gelu_tanh", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_fp32_failed)
{
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    int8_t cubeMathType = op::USE_HF32;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "gelu_erf", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_fused_op_type_nullptr)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, (char*)nullptr, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_add_x3_nullptr)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "add", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_dtype_mismatch_x1_x2)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_dtype_mismatch_y)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_nz_format_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 1, 16, 16});
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_relu_3d_2d_fp16_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_dim_mismatch_x_y)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_relu_shared_x2_batch_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_relu_shared_x2_invalid_y_batch)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1({2, 3, 4, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2({8, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    for (const auto& shape : vector<vector<int64_t>>{{2, 4, 4, 16}, {4, 16}, {1, 2, 3, 4, 16}, {3, 2, 4, 16}}) {
        TensorDesc y(shape, ACL_FLOAT16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1, x2, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", 0),
                            OUTPUT(y));
        uint64_t workspace_size = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_fusedmatmul_test, dav3510_test_relu_3d_2d_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({50, 1, 448}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({448, 896}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({896}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({50, 1, 896}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", op::USE_HF32),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_3d_2d_failed)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({50, 1, 448}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({448, 896}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({50, 1, 896}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_2d_fp16_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({64, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_2d_fp32_keep_dtype_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({64, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_bmm_fp32_keep_dtype_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({50, 8, 448}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({50, 448, 896}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({896}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({50, 8, 896}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, ascend910b_test_gelu_not_support)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({64, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "gelu_tanh", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_bmm_relu_fp16)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 128, 512}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 512, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 128, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_bmm_relu_with_bias)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 128, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 256, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 128, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_bmm_empty_fp16)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 128, 512}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 512, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 128, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_bmm_empty_with_bias)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 128, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 256, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 128, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_relu_4d_2d_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 25, 1, 448}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({448, 896}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({896}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 25, 1, 896}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", op::USE_HF32),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_relu_shared_x2_4d_5d_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 25, 1, 448}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({1, 1, 1, 448, 896}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({896}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 2, 25, 1, 896}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", op::USE_HF32),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_x3_mm_shape_mismatch)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc c_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, c_desc, "add", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_16cast32_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "16cast32", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_16cast32_y_dtype_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "16cast32", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// ============================================================================
// issue #10803: 空 Tensor（K=0/M=0/N=0）op_api 早退
// 修复前：空 shape 直达 MatMulV3 tiling 被拒，UT 侧返回 ACLNN_ERR_INNER_NULLPTR
//         （真机上 tiling 拒绝映射为 561103 内部错误，两者不要混写）
// 修复后：y 空 -> 直接早退（ws=0）；K=0 且 y 非空 -> BuildEmptyTensorGraph 写零
// ============================================================================
namespace {
constexpr float TEST_ALPHA_NON_DEFAULT = 2.0F;
constexpr float TEST_BETA_NON_DEFAULT = 3.0F;
constexpr float TEST_SCALE_DEFAULT_VALUE = 1.0F;
} // namespace

// issue 主场景：A2/A3 relu K=0 无 bias，fp16
TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_empty_k_fp16_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_empty_k_bf16_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_empty_k_fp32_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclnnFusedMatmul,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::ALLOW_FP32_DOWN_PRECISION),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// M=0：输出为空 Tensor，早退且 ws=0
TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_empty_m_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0UL);
}

// N=0：输出为空 Tensor，早退且 ws=0
TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_empty_n_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0UL);
}

// 3D BatchMatMul K=0
TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_empty_k_bmm_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({2, 16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// K=0 + bias：文档约定仍拦截（161002），修复不改变该行为
TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_empty_k_with_bias_failed)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// V2 接口复用同一入口，一并修复
TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_empty_k_v2_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    ScalarDesc one_desc = ScalarDesc(TEST_SCALE_DEFAULT_VALUE, ACL_FLOAT);
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, one_desc, one_desc, "relu", op::KEEP_DTYPE),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// A5（DAV_3510）："" 模式 K=0，同样走早退清零
TEST_F(l2_fusedmatmul_test, dav3510_test_empty_op_empty_k_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// A5 relu K=0
TEST_F(l2_fusedmatmul_test, dav3510_test_relu_empty_k_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// A5 gelu_erf K=0：gelu(0)=0，Fill 清零语义正确
TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_erf_empty_k_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "gelu_erf", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// mul K=0：y = 0 * x3，保留乘法以传播 x3 中的 NaN/Inf（0*NaN=NaN），不能直接清零
TEST_F(l2_fusedmatmul_test, dav3510_test_mul_empty_k_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "mul", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// M=0 但 y 非空：形状不自洽，第一段校验须拦截为参数非法，不能静默写零
TEST_F(l2_fusedmatmul_test, ascend910b_test_empty_m_nonempty_y_failed)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// N=0 但 y 非空：形状不自洽，第一段校验须拦截为参数非法
TEST_F(l2_fusedmatmul_test, ascend910b_test_empty_n_nonempty_y_failed)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// K=0 且 N=0 但 y 非空：形状不自洽，第一段校验须拦截为参数非法
TEST_F(l2_fusedmatmul_test, ascend910b_test_empty_k_zero_n_nonempty_y_failed)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// K=0 scale_add：matmul贡献为0，早退按 y = beta*x3 写回，beta须生效
TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_empty_k_beta_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 0}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 0, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({2, 3, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 4}, ACL_BF16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(TEST_ALPHA_NON_DEFAULT, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(TEST_BETA_NON_DEFAULT, ACL_FLOAT);
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", op::USE_HF32),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// K=0 scale_add fp32(HF32)
TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_empty_k_fp32_hf32_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(TEST_ALPHA_NON_DEFAULT, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(TEST_BETA_NON_DEFAULT, ACL_FLOAT);
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", op::USE_HF32),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// K=0 仅alpha非默认：alpha作用于matmul结果0，输出仍为x3
TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_empty_k_alpha_only_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 0, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(TEST_ALPHA_NON_DEFAULT, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(TEST_SCALE_DEFAULT_VALUE, ACL_FLOAT);
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", op::USE_HF32),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// 二维 K=0 scale_add：上游支持二维scale_add后，K=0早退同样放行，输出为beta*x3
TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_empty_k_2d_beta_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({3, 0}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({3, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3, 4}, ACL_BF16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(TEST_ALPHA_NON_DEFAULT, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(TEST_BETA_NON_DEFAULT, ACL_FLOAT);
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", op::USE_HF32),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// scale_add 仍要求 B/M/N>0：M=0 配非默认scale须拦截
TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_empty_m_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 0, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 4, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({2, 0, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 0, 4}, ACL_BF16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(TEST_ALPHA_NON_DEFAULT, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(TEST_BETA_NON_DEFAULT, ACL_FLOAT);
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", op::USE_HF32),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// K=0 但 y 的 M/N 与 x1/x2 推导输出不一致：早退绕过下游tiling，须在第一段拦截，不能静默写零
TEST_F(l2_fusedmatmul_test, dav3510_test_empty_k_y_shape_mismatch_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// relu合并batch场景 K=0：y为标准[B,M,N]，早退清零须放行
TEST_F(l2_fusedmatmul_test, dav3510_test_relu_empty_k_merge_batch_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 4, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({1, 0, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// relu合并batch场景 K=0：y为合并M的[B*M,N]形式，总元素数一致须放行
TEST_F(l2_fusedmatmul_test, dav3510_test_relu_empty_k_merge_batch_merged_y_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 4, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({1, 0, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({8, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// V1 add K=0（beta 恒为默认值 1）：早退按 y = 0 + x3 写回
TEST_F(l2_fusedmatmul_test, dav3510_test_add_empty_k_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "add", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// A5 gelu_tanh K=0：gelu_tanh(0)=0，Fill 清零语义正确
TEST_F(l2_fusedmatmul_test, dav3510_test_gelu_tanh_empty_k_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "gelu_tanh", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

// relu合并batch场景 K=0：y=[4,8] 总元素数与 mergedM*N(8*8) 不符，须在第一段拦截
TEST_F(l2_fusedmatmul_test, dav3510_test_relu_empty_k_merge_batch_bad_numel_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 4, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({1, 0, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// K=0 scale_add：x3 与 y 形状不一致须拦截；此处 x3 批轴取 1（CheckX3Shape 允许批轴为 1），
// 以确保真正走到 CheckFmmWithScaleAddScenario 新增的 K=0 分支，而不是被更早的 CheckX3Shape 拦下
TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_empty_k_x3_shape_mismatch_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 0}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 0, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({1, 3, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 4}, ACL_BF16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(TEST_ALPHA_NON_DEFAULT, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(TEST_BETA_NON_DEFAULT, ACL_FLOAT);
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", op::USE_HF32),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// K=0 scale_add + bias：K=0 配 bias 仍按既有校验拦截（CheckKZeroBias），返回码不变
TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_empty_k_with_bias_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 0}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 0, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({2, 3, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 4}, ACL_BF16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(TEST_ALPHA_NON_DEFAULT, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(TEST_BETA_NON_DEFAULT, ACL_FLOAT);
    auto ut = OP_API_UT(aclnnFusedMatmulV2,
                        INPUT(x1_desc, x2_desc, bias_desc, x3_desc, alpha_desc, beta_desc, "add", op::USE_HF32),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// 3D B=0：x1/x2/y 均为空 Tensor，早退成功且 ws=0
TEST_F(l2_fusedmatmul_test, ascend910b_test_relu_empty_batch_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({0, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({0, 16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "relu", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0UL);
}

// x1/x2 为空且 y 为空时按设计直接早退成功（ws=0、不写 y）；
// y 为空且与 x1/x2 推导输出形状不一致这一情形当前不做校验，属已知边界（与 PR !19207 行为一致），
// 后续如需收紧须重新评估 M=0/N=0 契约
TEST_F(l2_fusedmatmul_test, dav3510_test_empty_k_empty_y_early_return_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "", op::KEEP_DTYPE),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0UL);
}

// V2 add K=0 且 alpha/beta 均为默认值（hasScaleInput=false 路径）：早退按 y = 0 + x3 写回
TEST_F(l2_fusedmatmul_test, dav3510_test_add_empty_k_v2_default_scale_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({0, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(TEST_SCALE_DEFAULT_VALUE, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(TEST_SCALE_DEFAULT_VALUE, ACL_FLOAT);
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", op::KEEP_DTYPE),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_empty_op_type_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_bias_nz_format_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 1, 16, 16});
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_x3_nz_format_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 4, 16, 16});
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "add", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_inner_precise_high_precision)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = op::USE_FP32_ADD;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_split_small_n_add)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({4, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_split_small_m_mul)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({8, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "mul", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_split_k_equal_1)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_split_x3_no_batch_2d)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_split_x3_no_batch_3d_batch1)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({1, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "mul", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_split_bmm_2d_add)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 16, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({4, 8, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "add", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_empty_tensor_16cast32)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({0, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    int8_t cubeMathType = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "16cast32", cubeMathType),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_16cast32_shape)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    for (const auto& [batch, k] : vector<array<int64_t, 2>>{{1, 256}, {2, 256}, {1, 0}}) {
        TensorDesc x1({batch, 16, k}, ACL_BF16, ACL_FORMAT_ND);
        TensorDesc x2({batch, k, 16}, ACL_BF16, ACL_FORMAT_ND);
        TensorDesc y({batch, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND);
        auto expected = batch == 1 && k != 0 ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID;
        uint64_t workspace_size = 0;
        auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1, x2, (aclTensor*)nullptr, (aclTensor*)nullptr, "16cast32", 0),
                            OUTPUT(y));
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), expected);
        auto ut_v2 = OP_API_UT(aclnnFusedMatmulV2,
                               INPUT(x1, x2, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclScalar*)nullptr,
                                     (aclScalar*)nullptr, "16cast32", 0),
                               OUTPUT(y));
        EXPECT_EQ(ut_v2.TestGetWorkspaceSize(&workspace_size), expected);
    }
}

TEST_F(l2_fusedmatmul_test, dav3510_test_k_zero_n_one_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    for (int64_t m : {1, 16}) {
        TensorDesc x1_desc({m, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc x2_desc({0, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc out_desc({m, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
        for (const char* fusedOpType : {"", "relu", "gelu_erf", "gelu_tanh"}) {
            SCOPED_TRACE(testing::Message() << "M=" << m << ", fusedOpType=" << fusedOpType);
            uint64_t workspace_size = 0;
            auto ut = OP_API_UT(aclnnFusedMatmul,
                                INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, fusedOpType, 0),
                                OUTPUT(out_desc));
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
            auto ut_v2 = OP_API_UT(aclnnFusedMatmulV2,
                                   INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr,
                                         (aclScalar*)nullptr, (aclScalar*)nullptr, fusedOpType, 0),
                                   OUTPUT(out_desc));
            EXPECT_EQ(ut_v2.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
        }
    }
}

TEST_F(l2_fusedmatmul_test, dav3510_test_empty_output_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    for (const auto& shape : vector<array<int64_t, 2>>{{0, 64}, {16, 0}}) {
        TensorDesc x1_desc({shape[0], 32}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc x2_desc({32, shape[1]}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc out_desc({shape[0], shape[1]}, ACL_FLOAT16, ACL_FORMAT_ND);
        uint64_t workspace_size = 1;
        auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "", 0),
                            OUTPUT(out_desc));
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
        EXPECT_EQ(workspace_size, 0UL);
        workspace_size = 1;
        auto ut_v2 = OP_API_UT(aclnnFusedMatmulV2,
                               INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclScalar*)nullptr,
                                     (aclScalar*)nullptr, "", 0),
                               OUTPUT(out_desc));
        EXPECT_EQ(ut_v2.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
        EXPECT_EQ(workspace_size, 0UL);
    }
}

TEST_F(l2_fusedmatmul_test, dav3510_test_sigmoid_transposed_x2_bias_uses_logical_n)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_BF16, ACL_FORMAT_ND, {1, 32}, 0, {64, 32});
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_BF16, ACL_FORMAT_ND);
    for (auto bias_dtype : {ACL_BF16, ACL_FLOAT}) {
        TensorDesc bias_desc = TensorDesc({1, 64}, bias_dtype, ACL_FORMAT_ND);
        ScalarDesc one_desc = ScalarDesc(1.0F, ACL_FLOAT);
        auto ut = OP_API_UT(aclnnFusedMatmulV2,
                            INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, one_desc, one_desc, "sigmoid", 0),
                            OUTPUT(out_desc));
        uint64_t workspace_size = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
    }
}

TEST_F(l2_fusedmatmul_test, dav3510_test_sigmoid_empty_inputs_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    for (const auto& shape : vector<array<int64_t, 3>>{{0, 32, 64}, {4, 0, 64}, {4, 32, 0}}) {
        TensorDesc x1_desc = TensorDesc({shape[0], shape[1]}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc x2_desc = TensorDesc({shape[1], shape[2]}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc out_desc = TensorDesc({shape[0], shape[2]}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnFusedMatmul,
                            INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "sigmoid", 0),
                            OUTPUT(out_desc));
        uint64_t workspace_size = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_fusedmatmul_test, dav3510_test_sigmoid_bias_shape)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    const vector<vector<int64_t>> bias_shapes = {{64}, {1, 64}, {64, 64}, {63}, {65}};
    for (size_t i = 0; i < bias_shapes.size(); ++i) {
        SCOPED_TRACE(i);
        TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc bias_desc = TensorDesc(bias_shapes[i], ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnFusedMatmulV2,
                            INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, (aclScalar*)nullptr,
                                  (aclScalar*)nullptr, "sigmoid", 0),
                            OUTPUT(out_desc));
        uint64_t workspace_size = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), i < 2 ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_fusedmatmul_test, dav3510_test_sigmoid_fp16_bf16_without_bias_success)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    for (auto dtype : {ACL_FLOAT16, ACL_BF16}) {
        TensorDesc x1_desc = TensorDesc({4, 32}, dtype, ACL_FORMAT_ND);
        TensorDesc x2_desc = TensorDesc({32, 64}, dtype, ACL_FORMAT_ND);
        TensorDesc out_desc = TensorDesc({4, 64}, dtype, ACL_FORMAT_ND);
        uint64_t workspace_size = 0;
        auto ut = OP_API_UT(aclnnFusedMatmul,
                            INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "sigmoid", 0),
                            OUTPUT(out_desc));
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
        auto ut_v2 = OP_API_UT(aclnnFusedMatmulV2,
                               INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclScalar*)nullptr,
                                     (aclScalar*)nullptr, "sigmoid", 0),
                               OUTPUT(out_desc));
        EXPECT_EQ(ut_v2.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
    }
}

TEST_F(l2_fusedmatmul_test, dav3510_test_default_x3_and_y_shape_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1({16, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2({256, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc y({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    uint64_t workspace_size = 0;
    auto ut = OP_API_UT(aclnnFusedMatmulV2,
                        INPUT(x1, x2, (aclTensor*)nullptr, x3, (aclScalar*)nullptr, (aclScalar*)nullptr, "", 0),
                        OUTPUT(y));
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
    for (const auto& shape : vector<vector<int64_t>>{{16, 16}, {32, 16}}) {
        TensorDesc wrongY(shape, ACL_FLOAT16, ACL_FORMAT_ND);
        auto ut_y = OP_API_UT(
            aclnnFusedMatmulV2,
            INPUT(x1, x2, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclScalar*)nullptr, (aclScalar*)nullptr, "", 0),
            OUTPUT(wrongY));
        EXPECT_EQ(ut_y.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_fusedmatmul_test, dav3510_test_sigmoid_x3_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    uint64_t workspace_size = 0;
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, "sigmoid", 0),
                        OUTPUT(out_desc));
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
    auto ut_v2 = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, (aclScalar*)nullptr, (aclScalar*)nullptr, "sigmoid", 0),
        OUTPUT(out_desc));
    EXPECT_EQ(ut_v2.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_sigmoid_batch_shape_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({1, 4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1, 4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmulV2,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, (aclScalar*)nullptr,
                              (aclScalar*)nullptr, "sigmoid", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_sigmoid_fp32_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "sigmoid", op::USE_HF32),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav3510_test_sigmoid_nondefault_scale_failed)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    for (const auto& scales : vector<array<float, 2>>{{2.0F, 1.0F}, {1.0F, 2.0F}}) {
        TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
        TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
        ScalarDesc alpha_desc = ScalarDesc(scales[0], ACL_FLOAT);
        ScalarDesc beta_desc = ScalarDesc(scales[1], ACL_FLOAT);
        auto ut = OP_API_UT(
            aclnnFusedMatmulV2,
            INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, alpha_desc, beta_desc, "sigmoid", 0),
            OUTPUT(out_desc));
        uint64_t workspace_size = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_fusedmatmul_test, dav9201_test_empty_op_type_success)
{
    NpuArchManager archManager(Ops::Base::DAV_9201);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav9201_test_relu_with_bias_success)
{
    NpuArchManager archManager(Ops::Base::DAV_9201);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav9201_test_16cast32_success)
{
    NpuArchManager archManager(Ops::Base::DAV_9201);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "16cast32", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav9201_test_16cast32_y_dtype_invalid)
{
    NpuArchManager archManager(Ops::Base::DAV_9201);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "16cast32", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_fusedmatmul_test, dav9202_test_empty_op_type_success)
{
    NpuArchManager archManager(Ops::Base::DAV_9202);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav9202_test_relu_with_bias_success)
{
    NpuArchManager archManager(Ops::Base::DAV_9202);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav9202_test_16cast32_success)
{
    NpuArchManager archManager(Ops::Base::DAV_9202);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "16cast32", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_fusedmatmul_test, dav9202_test_16cast32_y_dtype_invalid)
{
    NpuArchManager archManager(Ops::Base::DAV_9202);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul,
                        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, (aclTensor*)nullptr, "16cast32", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// bias 维数非法（3D）时应命中 bias 维数校验日志并拦截
TEST_F(l2_fusedmatmul_test, dav3510_test_bias_dim_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({1, 1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedMatmul, INPUT(x1_desc, x2_desc, bias_desc, (aclTensor*)nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// scale_add 场景 x3 形状与矩阵乘结果不匹配时应命中 shape 校验日志并拦截
TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_shape_mismatch_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 10}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 10, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({2, 3, 5}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 5}, ACL_BF16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(2.0F, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(3.0F, ACL_FLOAT);
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", op::USE_HF32),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// scale_add 场景 x3 batch 与 x1/x2/y 不一致时应命中 B/M/N/K 约束日志并拦截
TEST_F(l2_fusedmatmul_test, dav3510_test_scale_add_batch_mismatch_invalid)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({2, 3, 10}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({2, 10, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc x3_desc = TensorDesc({1, 3, 4}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 3, 4}, ACL_BF16, ACL_FORMAT_ND);
    ScalarDesc alpha_desc = ScalarDesc(2.0F, ACL_FLOAT);
    ScalarDesc beta_desc = ScalarDesc(3.0F, ACL_FLOAT);
    auto ut = OP_API_UT(
        aclnnFusedMatmulV2,
        INPUT(x1_desc, x2_desc, (aclTensor*)nullptr, x3_desc, alpha_desc, beta_desc, "add", op::USE_HF32),
        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}
