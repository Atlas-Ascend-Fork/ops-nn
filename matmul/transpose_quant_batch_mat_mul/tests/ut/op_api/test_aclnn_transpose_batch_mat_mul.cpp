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
#include <float.h>
#include <gmock/gmock.h>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_transpose_quant_batch_mat_mul.h"

#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/inner/types.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;
using namespace std;

class l2_transpose_quant_batch_mat_mul_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_transpose_quant_batch_mat_mul_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_transpose_quant_batch_mat_mul_test TearDown" << endl; }
};

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_case_01)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t Batch = 16;
    // 1 0 2
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    // 0 1 2
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    vector<int64_t> perm_x1 = {1, 0, 2};
    vector<int64_t> perm_x2 = {0, 1, 2};
    vector<int64_t> perm_y = {1, 0, 2};
    TensorDesc x1Scale_desc = TensorDesc(
        {
            32,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc(
        {
            128,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    auto perm_x1_desc = IntArrayDesc(perm_x1);
    auto perm_x2_desc = IntArrayDesc(perm_x2);
    auto perm_y_desc = IntArrayDesc(perm_y);
    int32_t groupSize = 0;
    int32_t dtype = 1; // FP16
    int32_t batch_split_factor = 1;
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, dtype, groupSize, perm_x1_desc,
                              perm_x2_desc, perm_y_desc, batch_split_factor),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_case_02)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t Batch = 16;
    // 1 0 2
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // 0 1 2
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    vector<int64_t> perm_x1 = {1, 0, 2};
    vector<int64_t> perm_x2 = {0, 1, 2};
    vector<int64_t> perm_y = {1, 0, 2};
    TensorDesc x1Scale_desc = TensorDesc(
        {
            32,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc(
        {
            128,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    auto perm_x1_desc = IntArrayDesc(perm_x1);
    auto perm_x2_desc = IntArrayDesc(perm_x2);
    auto perm_y_desc = IntArrayDesc(perm_y);
    int32_t groupSize = 0;
    int32_t dtype = 1; // FP16
    int32_t batch_split_factor = 1;
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, dtype, groupSize, perm_x1_desc,
                              perm_x2_desc, perm_y_desc, batch_split_factor),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_case_03)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t Batch = 16;
    // 1 0 2
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    // 0 1 2
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    vector<int64_t> perm_x1 = {1, 0, 2};
    vector<int64_t> perm_x2 = {0, 1, 2};
    vector<int64_t> perm_y = {1, 0, 2};
    TensorDesc x1Scale_desc = TensorDesc(
        {
            32,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc(
        {
            128,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    auto perm_x1_desc = IntArrayDesc(perm_x1);
    auto perm_x2_desc = IntArrayDesc(perm_x2);
    auto perm_y_desc = IntArrayDesc(perm_y);
    int32_t groupSize = 0;
    int32_t dtype = 27; // BF16
    int32_t batch_split_factor = 1;
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, dtype, groupSize, perm_x1_desc,
                              perm_x2_desc, perm_y_desc, batch_split_factor),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_case_04)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t Batch = 16;
    // 1 0 2
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // 0 1 2
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    vector<int64_t> perm_x1 = {1, 0, 2};
    vector<int64_t> perm_x2 = {0, 1, 2};
    vector<int64_t> perm_y = {1, 0, 2};
    TensorDesc x1Scale_desc = TensorDesc(
        {
            32,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc(
        {
            128,
        },
        ACL_FLOAT, ACL_FORMAT_ND);
    auto perm_x1_desc = IntArrayDesc(perm_x1);
    auto perm_x2_desc = IntArrayDesc(perm_x2);
    auto perm_y_desc = IntArrayDesc(perm_y);
    int32_t groupSize = 0;
    int32_t dtype = 27; // BF16
    int32_t batch_split_factor = 1;
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, dtype, groupSize, perm_x1_desc,
                              perm_x2_desc, perm_y_desc, batch_split_factor),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_case_05)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 35;
    int64_t K = 192;
    int64_t N = 744;
    int64_t Batch = 32;
    // 1 0 2
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    // 0 1 2
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    vector<int64_t> perm_x1 = {1, 0, 2};
    vector<int64_t> perm_x2 = {0, 2, 1};
    vector<int64_t> perm_y = {1, 0, 2};
    TensorDesc x1Scale_desc = TensorDesc({35, 32, 3, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({32, 744, 3, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    auto perm_x1_desc = IntArrayDesc(perm_x1);
    auto perm_x2_desc = IntArrayDesc(perm_x2);
    auto perm_y_desc = IntArrayDesc(perm_y);
    int32_t groupSize = 0;
    int32_t dtype = 27; // BF16
    int32_t batch_split_factor = 1;
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, dtype, groupSize, perm_x1_desc,
                              perm_x2_desc, perm_y_desc, batch_split_factor),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_success_fp8_expect)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 512}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_hifp8_x1scale_null)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, nullptr, x2Scale_desc, 1, 0, p1, p2, py, 1), OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_hifp8_bf16_out)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, nullptr, x2Scale_desc, 27, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mx_groupsize)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t Batch = 16;
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({M, Batch, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({Batch, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    int64_t groupSize = 32;
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, groupSize, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mx_weight_nz)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    int64_t M = 32;
    int64_t K = 512;
    int64_t N = 128;
    int64_t B = 16;
    int64_t K0 = 16;
    int64_t N0 = 16;
    TensorDesc x1_desc = TensorDesc({M, B, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({B, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0,
                                    {B, N / N0, K / K0, K0, N0});
    TensorDesc x1Scale_desc = TensorDesc({M, B, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({B, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, B, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    int64_t groupSize = 32;
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, groupSize, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// HIFP4 only exists on Ascend960PR/DT. On DAV_3510 the aclnn entry must reject it with
// ACLNN_ERR_PARAM_INVALID instead of falling through to tiling or a missing kernel.
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_hifp4_rejected)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32, 16, 4, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({16, 4, 64, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 64, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// On Ascend960PR/DT the aclnn entry must let HIFP4 through to tiling.
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav9201_tqbmm_hifp4_accepted)
{
    op::NpuArchManager archManager(Ops::Base::DAV_9201);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32, 16, 4, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({16, 4, 64, 1}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 64, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_invalid_empty)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({0}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_invalid_perm_x1)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 512}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_invalid_bias)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 512}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc bias_desc = TensorDesc({128}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, bias_desc, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_invalid_batch_split)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 512}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 2),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_invalid_fp8_k)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// UT-EVEN-N-001 (v005 R-EVEN-N-007): MXFP4 x permX2 = [0, 1, 2] packs two fp4 values per byte along
// N, so the logical N must be even. An odd N must be rejected in GetWorkspaceSize with
// ACLNN_ERR_PARAM_INVALID (161002), before any executor is created.
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mxfp4_perm012_odd_n_rejected)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t kM = 16;
    constexpr int64_t kBatch = 4;
    constexpr int64_t kK = 64;
    constexpr int64_t kNumGroup = 1; // kK / 64
    constexpr int64_t kGroupsPerScaleSlot = 2;
    constexpr int32_t kDtypeBf16 = 27;
    constexpr int32_t kGroupSize = 32;
    constexpr int32_t kBatchSplitFactor = 1;
    const std::vector<int64_t> kPermX1 = {1, 0, 2};
    const std::vector<int64_t> kPermX2PackedN = {0, 1, 2};
    const std::vector<int64_t> kPermY = {1, 0, 2};
    for (const int64_t oddN : {int64_t{127}, int64_t{3}, int64_t{1}}) {
        TensorDesc x1_desc = TensorDesc({kM, kBatch, kK}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
        TensorDesc x2_desc = TensorDesc({kBatch, kK, oddN}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
        TensorDesc x1Scale_desc = TensorDesc({kM, kBatch, kNumGroup, kGroupsPerScaleSlot}, ACL_FLOAT8_E8M0,
                                             ACL_FORMAT_ND);
        TensorDesc x2Scale_desc = TensorDesc({kBatch, kNumGroup, oddN, kGroupsPerScaleSlot}, ACL_FLOAT8_E8M0,
                                             ACL_FORMAT_ND);
        TensorDesc out_desc = TensorDesc({kM, kBatch, oddN}, ACL_BF16, ACL_FORMAT_ND);
        auto p1 = IntArrayDesc(kPermX1);
        auto p2 = IntArrayDesc(kPermX2PackedN);
        auto py = IntArrayDesc(kPermY);
        auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                            INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, kDtypeBf16, kGroupSize, p1, p2,
                                  py, kBatchSplitFactor),
                            OUTPUT(out_desc));
        uint64_t ws = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
    }
}

// UT-EVEN-N-001 zero-trigger companions: even N is unaffected, and the check is limited to the
// 4-bit packed dtype - 1-byte dtypes (MXFP8 / HIFP8) keep odd N legal. permX2 = [0, 2, 1] maps
// the packed axis to K, not N, so an odd N there is also untouched.
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mxfp4_perm012_even_n_and_1byte_odd_n_accepted)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t kM = 16;
    constexpr int64_t kBatch = 4;
    constexpr int64_t kK = 64;
    constexpr int64_t kNumGroup = 1;
    constexpr int64_t kGroupsPerScaleSlot = 2;
    constexpr int32_t kDtypeBf16 = 27;
    constexpr int32_t kGroupSize = 32;
    constexpr int32_t kBatchSplitFactor = 1;
    constexpr int64_t kNEven = 128;
    constexpr int64_t kNOdd = 127;
    constexpr int64_t kNOddHifp8 = 513;
    const std::vector<int64_t> kPermX1 = {1, 0, 2};
    const std::vector<int64_t> kPermX2PackedN = {0, 1, 2};
    const std::vector<int64_t> kPermX2PackedK = {0, 2, 1};
    const std::vector<int64_t> kPermY = {1, 0, 2};
    const std::vector<int64_t> kScalarScaleShape = {1};
    const auto build = [&kM, &kBatch, &kK, &kNumGroup, &kDtypeBf16, &kGroupSize, &kBatchSplitFactor, &kPermX1, &kPermY](
                           aclDataType dtype, int64_t n, std::vector<int64_t> permX2, aclDataType scaleDtype,
                           std::vector<int64_t> x2ScaleShape, std::vector<int64_t> x1ScaleShape) {
        TensorDesc x1_desc = TensorDesc({kM, kBatch, kK}, dtype, ACL_FORMAT_ND);
        // permX2 = [0, 1, 2]: x2 is given as [B, K, N]; permX2 = [0, 2, 1]: x2 is given as [B, N, K].
        const bool packedAxisIsK = permX2[2] == 1;
        TensorDesc x2_desc = TensorDesc(
            packedAxisIsK ? std::vector<int64_t>{kBatch, n, kK} : std::vector<int64_t>{kBatch, kK, n}, dtype,
            ACL_FORMAT_ND);
        TensorDesc x1Scale_desc = TensorDesc(x1ScaleShape, scaleDtype, ACL_FORMAT_ND);
        TensorDesc x2Scale_desc = TensorDesc(x2ScaleShape, scaleDtype, ACL_FORMAT_ND);
        TensorDesc out_desc = TensorDesc({kM, kBatch, n}, ACL_BF16, ACL_FORMAT_ND);
        auto p1 = IntArrayDesc(kPermX1);
        auto p2 = IntArrayDesc(permX2);
        auto py = IntArrayDesc(kPermY);
        auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                            INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, kDtypeBf16, kGroupSize, p1, p2,
                                  py, kBatchSplitFactor),
                            OUTPUT(out_desc));
        uint64_t ws = 0;
        return ut.TestGetWorkspaceSize(&ws);
    };
    // MXFP4, permX2 = [0, 1, 2], even N: not rejected.
    EXPECT_EQ(build(ACL_FLOAT4_E2M1, kNEven, kPermX2PackedN, ACL_FLOAT8_E8M0,
                    {kBatch, kNumGroup, kNEven, kGroupsPerScaleSlot}, {kM, kBatch, kNumGroup, kGroupsPerScaleSlot}),
              ACLNN_SUCCESS);
    // MXFP4, permX2 = [0, 2, 1], odd N: the packed axis is K, N is not constrained.
    EXPECT_EQ(build(ACL_FLOAT4_E2M1, kNOdd, kPermX2PackedK, ACL_FLOAT8_E8M0,
                    {kBatch, kNOdd, kNumGroup, kGroupsPerScaleSlot}, {kM, kBatch, kNumGroup, kGroupsPerScaleSlot}),
              ACLNN_SUCCESS);
    // MXFP8 (1 byte per value), permX2 = [0, 1, 2], odd N: no fp4x2 packing, not rejected.
    EXPECT_EQ(build(ACL_FLOAT8_E4M3FN, kNOdd, kPermX2PackedN, ACL_FLOAT8_E8M0,
                    {kBatch, kNumGroup, kNOdd, kGroupsPerScaleSlot}, {kM, kBatch, kNumGroup, kGroupsPerScaleSlot}),
              ACLNN_SUCCESS);
    // HIFP8 (1 byte per value), permX2 = [0, 1, 2], odd N (the 041~048 shape, N = 513): not rejected.
    EXPECT_EQ(build(ACL_HIFLOAT8, kNOddHifp8, kPermX2PackedN, ACL_UINT64, {kNOddHifp8}, kScalarScaleShape),
              ACLNN_SUCCESS);
}

// UT-EVEN-N-003 (v005 OD-501 = A): the N-even constraint also covers HIFP4 (4-bit packed dtype).
// On DAV_9201 (Ascend960PR), where HIFP4 is allowed, an odd N must be rejected by the same check.
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav9201_tqbmm_hifp4_perm012_odd_n_rejected)
{
    op::NpuArchManager archManager(Ops::Base::DAV_9201);
    constexpr int64_t kM = 32;
    constexpr int64_t kBatch = 16;
    constexpr int64_t kK = 256;
    constexpr int64_t kNumGroup = 4;
    constexpr int64_t kGroupsPerScaleSlot = 1;
    constexpr int64_t kNOdd = 127;
    constexpr int64_t kNEven = 64;
    constexpr int32_t kDtypeFp16 = 1;
    constexpr int32_t kGroupSizeNone = 0;
    constexpr int32_t kBatchSplitFactor = 1;
    const std::vector<int64_t> kPermX1 = {1, 0, 2};
    const std::vector<int64_t> kPermX2PackedN = {0, 1, 2};
    const std::vector<int64_t> kPermY = {1, 0, 2};
    TensorDesc x1_desc = TensorDesc({kM, kBatch, kK}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({kBatch, kK, kNOdd}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({kM, kBatch, kNumGroup, kGroupsPerScaleSlot}, ACL_HIFLOAT4_SCALE,
                                         ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({kBatch, kNumGroup, kNOdd, kGroupsPerScaleSlot}, ACL_HIFLOAT4_SCALE,
                                         ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({kM, kBatch, kNOdd}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(kPermX1);
    auto p2 = IntArrayDesc(kPermX2PackedN);
    auto py = IntArrayDesc(kPermY);
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, kDtypeFp16, kGroupSizeNone, p1, p2,
                              py, kBatchSplitFactor),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
    // Even N keeps HIFP4 accepted on DAV_9201 (the dav9201_tqbmm_hifp4_accepted baseline shape).
    TensorDesc x2Even_desc = TensorDesc({kBatch, kK, kNEven}, ACL_HIFLOAT4, ACL_FORMAT_ND);
    TensorDesc x2ScaleEven_desc = TensorDesc({kBatch, kNumGroup, kNEven, kGroupsPerScaleSlot}, ACL_HIFLOAT4_SCALE,
                                             ACL_FORMAT_ND);
    TensorDesc outEven_desc = TensorDesc({kM, kBatch, kNEven}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto utEven = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                            INPUT(x1_desc, x2Even_desc, nullptr, x1Scale_desc, x2ScaleEven_desc, kDtypeFp16,
                                  kGroupSizeNone, p1, p2, py, kBatchSplitFactor),
                            OUTPUT(outEven_desc));
    uint64_t wsEven = 0;
    EXPECT_EQ(utEven.TestGetWorkspaceSize(&wsEven), ACLNN_SUCCESS);
}

TEST_F(l2_transpose_quant_batch_mat_mul_test, unsupported_soc)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({32, 16, 512}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 512, 128}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// WeightNz HIFP8 反例：x1Scale 形状 (64,) 而非合法的 (1,) 或 nullptr，
// 验证返回码 ACLNN_ERR_PARAM_INVALID，同时覆盖 WeightNz 入口
// 的 opName（函数传参）指向 aclnnTransposeQuantBatchMatMulWeightNzGetWorkspaceSize。
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_weightnz_hifp8_x1scale_invalid_shape)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({64}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// x1 连续 strides 但 viewOffset 远大于 storage，第一段接口必须在构图前拦截。
// 修复前该描述符会进入 kernel，执行阶段报 507015 [aicore exception]。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_x1_offset_huge)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t Batch = 16;
    const std::vector<int64_t> x1Strides = {Batch * K, K, 1};
    const std::vector<int64_t> x1Storage = {M, Batch, K};
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND, x1Strides, 100000000, x1Storage);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({M}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({N}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto permX1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto permX2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto permY = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, permX1, permX2, permY, 1),
                        OUTPUT(out_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// x1 连续 strides、storage 与 view 同形，offset=1 时展开访问越过 storage 末尾。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_x1_offset_boundary)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t Batch = 16;
    const std::vector<int64_t> x1Strides = {Batch * K, K, 1};
    const std::vector<int64_t> x1Storage = {M, Batch, K};
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND, x1Strides, 1, x1Storage);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({M}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({N}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto permX1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto permX2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto permY = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, permX1, permX2, permY, 1),
                        OUTPUT(out_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 合法非连续切片：x1 strides 在 batch 维留出间隔（IsContiguous 为 false），非零 offset 与展开访问均在 storage 内。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_valid_x1_offset_slice)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t Batch = 16;
    const std::vector<int64_t> x1Strides = {Batch * K + 1, K, 1};
    const std::vector<int64_t> x1Storage = {M + 2, Batch, K};
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND, x1Strides, Batch * K, x1Storage);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({M}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({N}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto permX1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto permX2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto permY = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, permX1, permX2, permY, 1),
                        OUTPUT(out_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// 非连续切片非法：与合法非连续切片相同的非连续 strides 和非零 offset，但 storage 只有 M+1 个 batch 平面，展开访问越过
// storage 末尾。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_x1_non_contiguous_offset)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t Batch = 16;
    const std::vector<int64_t> x1Strides = {Batch * K + 1, K, 1};
    const std::vector<int64_t> x1Storage = {M + 1, Batch, K};
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND, x1Strides, Batch * K, x1Storage);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({M}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({N}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto permX1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto permX2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto permY = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, permX1, permX2, permY, 1),
                        OUTPUT(out_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 逐参数负向：x2 连续 strides、storage 与 view 同形，offset=1 时展开访问越过 storage 末尾。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_x2_offset)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t Batch = 16;
    const std::vector<int64_t> x2Strides = {K * N, N, 1};
    const std::vector<int64_t> x2Storage = {Batch, K, N};
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND, x2Strides, 1, x2Storage);
    TensorDesc x1Scale_desc = TensorDesc({M}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({N}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto permX1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto permX2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto permY = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, permX1, permX2, permY, 1),
                        OUTPUT(out_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 逐参数负向：x1Scale 越界。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_x1scale_offset)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t Batch = 16;
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({M}, ACL_FLOAT, ACL_FORMAT_ND, {1}, 1, {M});
    TensorDesc x2Scale_desc = TensorDesc({N}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto permX1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto permX2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto permY = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, permX1, permX2, permY, 1),
                        OUTPUT(out_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 逐参数负向：x2Scale 越界。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_x2scale_offset)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t Batch = 16;
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({M}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({N}, ACL_FLOAT, ACL_FORMAT_ND, {1}, 1, {N});
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto permX1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto permX2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto permY = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, permX1, permX2, permY, 1),
                        OUTPUT(out_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 逐参数负向：out 越界。out 由 ViewCopy 写入，同样需要在构图前拦截。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_out_offset)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t Batch = 16;
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({M}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({N}, ACL_FLOAT, ACL_FORMAT_ND);
    const std::vector<int64_t> outStrides = {Batch * N, N, 1};
    const std::vector<int64_t> outStorage = {M, Batch, N};
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND, outStrides, 1, outStorage);
    auto permX1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto permX2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto permY = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, permX1, permX2, permY, 1),
                        OUTPUT(out_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// x1 strides 超出 storage 展开范围（offset 本身合法），第一段接口必须在构图前拦截。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_x1_strides_beyond_storage)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t Batch = 16;
    const std::vector<int64_t> x1Strides = {Batch * K + 1, K, 1};
    const std::vector<int64_t> x1Storage = {M, Batch, K};
    TensorDesc x1_desc = TensorDesc({M, Batch, K}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND, x1Strides, 0, x1Storage);
    TensorDesc x2_desc = TensorDesc({Batch, K, N}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);
    TensorDesc x1Scale_desc = TensorDesc({M}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({N}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, Batch, N}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto permX1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto permX2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto permY = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMul,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 1, 0, permX1, permX2, permY, 1),
                        OUTPUT(out_desc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// WeightNz 正例：x2 为 3 维逻辑 view + 5 维 NZ storage（FP4 值单位，N0 = 64），permX2 = [0, 1, 2]。
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mxfp4_weight_nz)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t B = 16;
    TensorDesc x1_desc = TensorDesc({M, B, K}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({B, K, N}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {}, 0,
                                    {B, (N + 63) / 64, (K + 15) / 16, 16, 64});
    TensorDesc x1Scale_desc = TensorDesc({M, B, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({B, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, B, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, 32, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// WeightNz 反例：FP4 storage 维按 4-bit 元素计数；末维 32 只声明半个 64 元素 fractal 行，
// 完整块读取会越过 storage，必须拦截。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_mxfp4_weight_nz_undersized_storage)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t B = 16;
    TensorDesc x1_desc = TensorDesc({M, B, K}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({B, K, N}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {}, 0,
                                    {B, (N + 63) / 64, (K + 15) / 16, 16, 32});
    TensorDesc x1Scale_desc = TensorDesc({M, B, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({B, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, B, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, 32, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// WeightNz 反例：x2 逻辑 batch stride 为 0（expand view），但 storage 只声明 1 个 batch 块；
// NZ kernel 按每个 batch 一个 padded 块连续读取全部 batch，必须拦截。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_weightnz_batch_expand_storage)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t B = 16;
    TensorDesc x1_desc = TensorDesc({M, B, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({B, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {0, N, 1}, 0,
                                    {1, (N + 31) / 32, (K + 15) / 16, 16, 32});
    TensorDesc x1Scale_desc = TensorDesc({M, B, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({B, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, B, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, 32, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// WeightNz 正例：HIFP8 x2 为 5 维 NZ storage（N0 = 32）、3 维逻辑 view，x1Scale 为空。
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_hifp8_weight_nz)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    TensorDesc x1_desc = TensorDesc({32, 16, 256}, ACL_HIFLOAT8, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({16, 256, 64}, ACL_HIFLOAT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {16, 2, 16, 16, 32});
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({32, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, nullptr, x2Scale_desc, 1, 0, p1, p2, py, 1), OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// WeightNz 正例：MXFP8 非对齐 N=72，x2 storage 按 N0 = 32 对齐填充（元素数大于 3 维 view），仍应合法。
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mxfp8_weight_nz_padded_storage)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 72;
    constexpr int64_t B = 16;
    TensorDesc x1_desc = TensorDesc({M, B, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({B, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 0,
                                    {B, (N + 31) / 32, (K + 15) / 16, 16, 32});
    TensorDesc x1Scale_desc = TensorDesc({M, B, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({B, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, B, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, 32, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// WeightNz 反例：非对齐 NZ storage 末尾块按完整 16xN0 块访问，非零 offset 即越界。
TEST_F(l2_transpose_quant_batch_mat_mul_test, dav3510_tqbmm_mxfp8_weight_nz_padded_invalid_offset)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 72;
    constexpr int64_t B = 16;
    TensorDesc x1_desc = TensorDesc({M, B, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({B, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 1,
                                    {B, (N + 31) / 32, (K + 15) / 16, 16, 32});
    TensorDesc x1Scale_desc = TensorDesc({M, B, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({B, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, B, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, 32, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// WeightNz 反例：x2 viewOffset 越界，应在构图前返回 ACLNN_ERR_PARAM_INVALID。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_invalid_weightnz_x2_offset)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t B = 16;
    TensorDesc x1_desc = TensorDesc({M, B, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({B, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, 100000000,
                                    {B, (N + 31) / 32, (K + 15) / 16, 16, 32});
    TensorDesc x1Scale_desc = TensorDesc({M, B, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({B, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, B, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, 32, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// WeightNz 正例：x2 storage 多 1 个 batch 块，offset 跳过 1 个 batch 块，展开访问仍在 storage 内。
TEST_F(l2_transpose_quant_batch_mat_mul_test, ascend91095_tqbmm_valid_weightnz_x2_offset)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    constexpr int64_t M = 32;
    constexpr int64_t K = 512;
    constexpr int64_t N = 128;
    constexpr int64_t B = 16;
    TensorDesc x1_desc = TensorDesc({M, B, K}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    TensorDesc x2_desc = TensorDesc({B, K, N}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {}, K * N,
                                    {B + 1, (N + 31) / 32, (K + 15) / 16, 16, 32});
    TensorDesc x1Scale_desc = TensorDesc({M, B, K / 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc x2Scale_desc = TensorDesc({B, K / 64, N, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({M, B, N}, ACL_BF16, ACL_FORMAT_ND);
    auto p1 = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto p2 = IntArrayDesc(std::vector<int64_t>{0, 1, 2});
    auto py = IntArrayDesc(std::vector<int64_t>{1, 0, 2});
    auto ut = OP_API_UT(aclnnTransposeQuantBatchMatMulWeightNz,
                        INPUT(x1_desc, x2_desc, nullptr, x1Scale_desc, x2Scale_desc, 27, 32, p1, p2, py, 1),
                        OUTPUT(out_desc));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}
