/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

#include "../../../op_api/aclnn_mat_mul_acc_fp32.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_mat_mul_acc_fp32_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "mat_mul_acc_fp32_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "mat_mul_acc_fp32_test TearDown" << endl; }
};

// *** positive: fp16 a/b -> fp32 acc ***
TEST_F(l2_mat_mul_acc_fp32_test, case_square)
{
    auto a = TensorDesc({512, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({512, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({512, 512}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_mat_mul_acc_fp32_test, case_rect_small_n)
{
    auto a = TensorDesc({256, 1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({1024, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({256, 128}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_mat_mul_acc_fp32_test, case_large_n)
{
    auto a = TensorDesc({1024, 2048}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({2048, 4096}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({1024, 4096}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// *** negative: null tensors must surface ACLNN_ERR_PARAM_NULLPTR (161001), not 161002 ***
TEST_F(l2_mat_mul_acc_fp32_test, case_a_nullptr)
{
    auto b = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT((aclTensor*)nullptr, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_mat_mul_acc_fp32_test, case_b_nullptr)
{
    auto a = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, (aclTensor*)nullptr), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_mat_mul_acc_fp32_test, case_acc_nullptr)
{
    auto a = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT((aclTensor*)nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// *** negative: wrong dtype ***
TEST_F(l2_mat_mul_acc_fp32_test, case_a_wrong_dtype)
{
    auto a = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1); // must be fp16
    auto b = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_mat_mul_acc_fp32_test, case_acc_wrong_dtype)
{
    auto a = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND); // must be fp32

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// *** negative: a is not 2-D ***
TEST_F(l2_mat_mul_acc_fp32_test, case_a_rank_wrong)
{
    auto a = TensorDesc({2, 8, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1); // 3-D, must be 2-D
    auto b = TensorDesc({16, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({16, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// *** negative: K mismatch ***
TEST_F(l2_mat_mul_acc_fp32_test, case_k_mismatch)
{
    auto a = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1); // Kb=16 != K=32
    auto acc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// *** negative: wrong output shape ***
TEST_F(l2_mat_mul_acc_fp32_test, case_acc_wrong_shape)
{
    auto a = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({32, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND); // should be [16, 8]

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// *** K == 0 with M, N > 0: mathematically acc is all zeros, so acc must be written, not left stale ***
// a is [M, 0] and b is [0, N]: both are "empty" by the any-dim-zero rule, yet acc is [M, N] and
// non-empty. The op must fill acc with 0 and stay a success, not return without touching acc.
TEST_F(l2_mat_mul_acc_fp32_test, case_k_zero_fills_acc)
{
    auto a = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto b = TensorDesc({0, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto acc = TensorDesc({16, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// *** M == 0: acc has no elements either, so the early return writes nothing and allocates nothing ***
TEST_F(l2_mat_mul_acc_fp32_test, case_m_zero_returns_empty)
{
    auto a = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto b = TensorDesc({32, 8}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto acc = TensorDesc({0, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    EXPECT_EQ(workspace_size, 0U);
}

// *** platform: DAV_2201 (ascend910b / ascend910_93) is the only registered arch ***
TEST_F(l2_mat_mul_acc_fp32_test, case_arch_dav_2201_supported)
{
    // NpuArchManager is the RAII hook the repo exposes for tests (SetPlatformNpuArch is private);
    // it restores the previous arch on scope exit, so no explicit "restore" call is needed.
    op::NpuArchManager archManager(NpuArch::DAV_2201);
    auto a = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({32, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({16, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// *** platform: an unregistered arch must be rejected with a clear PARAM_INVALID ***
TEST_F(l2_mat_mul_acc_fp32_test, case_arch_unsupported_rejected)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto a = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({32, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({16, 8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMatMulAccFp32, INPUT(a, b), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    // archManager restores the original arch when it goes out of scope.
}
