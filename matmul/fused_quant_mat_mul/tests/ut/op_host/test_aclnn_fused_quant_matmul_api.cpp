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
#include <thread>
#include <gmock/gmock.h>
#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_fused_quant_matmul.h"
#include "../../../op_host/op_api/aclnn_fused_quant_matmul_weight_nz.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;
using namespace op;

class l2_FusedQuantMatmul_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_FusedQuantMatmul_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_FusedQuantMatmul_test TearDown" << endl; }

    static aclnnStatus TestA8W8WorkspaceSize(int64_t k, int64_t n, bool weightNz)
    {
        SocVersionManager versionManager(SocVersion::ASCEND910B);
        constexpr int64_t m = 4;
        TensorDesc x1_desc({m, k}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc x1Scale_desc({m}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc x2Scale_desc({n}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc out_desc({m, n}, ACL_BF16, ACL_FORMAT_ND);
        uint64_t workspace_size = 0;
        if (weightNz) {
            // GetWeightNzShape for non-transposed INT8 uses {ceil(N / 32), ceil(K / 16), 16, 32}.
            TensorDesc x2_desc({k, n}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {(n + 31) / 32, (k + 15) / 16, 16, 32});
            auto ut = OP_API_UT(aclnnFusedQuantMatmulWeightNz,
                                INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, "gelu_erf", 0),
                                OUTPUT(out_desc));
            return ut.TestGetWorkspaceSize(&workspace_size);
        }
        TensorDesc x2_desc({k, n}, ACL_INT8, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                            INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, "gelu_erf", 0),
                            OUTPUT(out_desc));
        return ut.TestGetWorkspaceSize(&workspace_size);
    }

    static aclnnStatus TestPackedA4W4WorkspaceSize(int64_t k, int64_t n)
    {
        SocVersionManager versionManager(SocVersion::ASCEND910B);
        constexpr int64_t m = 4;
        constexpr int64_t packSize = 8;
        // k and n are logical INT4 dimensions. Each INT32 packs eight INT4 values.
        TensorDesc x1_desc({m, k / packSize}, ACL_INT32, ACL_FORMAT_ND);
        TensorDesc x2_desc({k, n / packSize}, ACL_INT32, ACL_FORMAT_ND);
        TensorDesc x1Scale_desc({m}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc x2Scale_desc({n}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc out_desc({m, n}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                            INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, "gelu_erf", 0),
                            OUTPUT(out_desc));
        uint64_t workspace_size = 0;
        return ut.TestGetWorkspaceSize(&workspace_size);
    }

    static aclnnStatus TestTransposedX1WorkspaceSize(int64_t m)
    {
        SocVersionManager versionManager(SocVersion::ASCEND910B);
        constexpr int64_t k = 32;
        constexpr int64_t n = 8;
        // The logical [M, K] view becomes [K, M] at L0 with transposeX1=true. The last axis is M.
        TensorDesc x1_desc({m, k}, ACL_INT8, ACL_FORMAT_ND, {1, m}, 0, {k, m});
        TensorDesc x2_desc({k, n}, ACL_INT8, ACL_FORMAT_ND);
        TensorDesc x1Scale_desc({m}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc x2Scale_desc({n}, ACL_FLOAT, ACL_FORMAT_ND);
        TensorDesc out_desc({m, n}, ACL_BF16, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                            INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, "gelu_erf", 0),
                            OUTPUT(out_desc));
        uint64_t workspace_size = 0;
        return ut.TestGetWorkspaceSize(&workspace_size);
    }
};

TEST_F(l2_FusedQuantMatmul_test, ascend910B1_test_case_A8W8_1)
{
    // A8W8_pertoken_perchannel_gelutanh_out_fp16
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, "gelu_tanh", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B1_test_case_A8W8_2)
{
    // A8W8_pertoken_perchannel_gelutanh_out_bf16
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, "gelu_tanh", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B1_test_case_A8W8_3)
{
    // A8W8_weightnz_pertoken_perchannel_geluerf_out_bf16
    TensorDesc x1_desc = TensorDesc({4, 32}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({32, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 2, 16, 32});
    TensorDesc x1Scale_desc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({4, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, "gelu_erf", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_invalid_fused_op_type)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, "relu", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_invalid_group_size)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, "gelu_tanh", 32),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_invalid_input_dtype_fp16)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, "gelu_tanh", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_invalid_x1_scale_shape)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, "gelu_tanh", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_invalid_x2_scale_shape)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, "gelu_tanh", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_unsupported_y_scale)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc yScale_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, yScale_desc, nullptr, nullptr, nullptr,
                              nullptr, nullptr, "gelu_tanh", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_unsupported_x3)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x3_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              x3_desc, "gelu_tanh", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_gelu_erf_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, "gelu_erf", 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_SUCCESS);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_fusedoptype_nullptr)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmul,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_weightnz_fusedoptype_nullptr)
{
    SocVersionManager versionManager(SocVersion::ASCEND910B);
    TensorDesc x1_desc = TensorDesc({27, 8}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2_desc = TensorDesc({8, 64}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x1Scale_desc = TensorDesc({27}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc x2Scale_desc = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    TensorDesc out_desc = TensorDesc({27, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnFusedQuantMatmulWeightNz,
                        INPUT(x1_desc, x2_desc, x1Scale_desc, x2Scale_desc, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, 0),
                        OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_nd_x1_last_dim_exceeds_limit)
{
    EXPECT_EQ(TestA8W8WorkspaceSize(65536, 64, false), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_nd_x2_last_dim_exceeds_limit)
{
    EXPECT_EQ(TestA8W8WorkspaceSize(32, 65536, false), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_weightnz_x1_last_dim_exceeds_limit)
{
    EXPECT_EQ(TestA8W8WorkspaceSize(65536, 64, true), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_weightnz_x2_last_dim_exceeds_limit)
{
    EXPECT_EQ(TestA8W8WorkspaceSize(32, 65536, true), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_nd_last_dim_at_limit)
{
    EXPECT_EQ(TestA8W8WorkspaceSize(65535, 64, false), ACLNN_SUCCESS);
    EXPECT_EQ(TestA8W8WorkspaceSize(32, 65535, false), ACLNN_SUCCESS);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_weightnz_last_dim_at_limit)
{
    EXPECT_EQ(TestA8W8WorkspaceSize(65535, 64, true), ACLNN_SUCCESS);
    EXPECT_EQ(TestA8W8WorkspaceSize(32, 65535, true), ACLNN_SUCCESS);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_packed_a4w4_x2_last_dim_exceeds_limit)
{
    EXPECT_EQ(TestPackedA4W4WorkspaceSize(256, 65536), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_packed_a4w4_x1_last_dim_exceeds_limit)
{
    EXPECT_EQ(TestPackedA4W4WorkspaceSize(65536, 8), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_packed_a4w4_last_dim_at_limit)
{
    // 65528 is the largest logical dimension below 65535 representable by an INT32-packed INT4 tensor.
    EXPECT_EQ(TestPackedA4W4WorkspaceSize(256, 65528), ACLNN_SUCCESS);
    EXPECT_EQ(TestPackedA4W4WorkspaceSize(65528, 8), ACLNN_SUCCESS);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_transposed_x1_last_dim_at_limit)
{
    EXPECT_EQ(TestTransposedX1WorkspaceSize(65535), ACLNN_SUCCESS);
}

TEST_F(l2_FusedQuantMatmul_test, ascend910B_transposed_x1_last_dim_exceeds_limit)
{
    EXPECT_EQ(TestTransposedX1WorkspaceSize(65536), ACLNN_ERR_PARAM_INVALID);
}
