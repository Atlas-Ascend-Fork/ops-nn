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
#include <cmath>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_batch_matmul.h"
#include "opdev/platform.h"
#include "op_api/op_api_def_nn.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace std;
using namespace op;
class l2_batch_matmul_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "batch_matmul_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "batch_matmul_test TearDown" << endl; }
};

TEST_F(l2_batch_matmul_test, case_1)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
}

TEST_F(l2_batch_matmul_test, case_2)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, case_3)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
}

TEST_F(l2_batch_matmul_test, case_4)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto
        out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, case_5)
{
    auto tensor_1_desc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, case_6)
{
    auto tensor_1_desc = TensorDesc({1, 1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND)
                               .ValueRange(-2, 2)
                               .Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, case_7)
{
    auto tensor_1_desc = nullptr;
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_batch_matmul_test, case_8)
{
    auto tensor_1_desc = TensorDesc({1, 0, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 0, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
    // ut.TestPrecision();
}

TEST_F(l2_batch_matmul_test, case_9)
{
    auto tensor_1_desc = TensorDesc({1, 0, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 0}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 0, 0}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
    // ut.TestPrecision();  // soc version  2. 二段接口
}

TEST_F(l2_batch_matmul_test, case_10)
{
    auto tensor_1_desc = TensorDesc({0, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({0, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({0, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
    // ut.TestPrecision();  // soc version  2. 二段接口
}

TEST_F(l2_batch_matmul_test, case_11)
{
    auto tensor_1_desc = TensorDesc({1, 5, 6}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 5, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 5, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, case_13)
{
    auto tensor_1_desc = TensorDesc({3, 5, 6}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({2, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({6, 5, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 910 Fp16 16Aligin Nd
TEST_F(l2_batch_matmul_test, ascend910A_case_14)
{
    auto tensor_1_desc = TensorDesc({16, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto tensor_1_desc_t = TensorDesc({16, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND, {512, 1, 16}, 0, {16, 32, 16})
                               .ValueRange(-2, 2);

    auto tensor_2_desc = TensorDesc({16, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto tensor_2_desc_t = TensorDesc({16, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {2048, 1, 32}, 0, {16, 64, 32})
                               .ValueRange(-2, 2);

    auto out_tensor_desc = TensorDesc({16, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND)
                               .ValueRange(-2, 2)
                               .Precision(0.005, 0.005);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
}

// 910 Fp16 16notAligin Nd
TEST_F(l2_batch_matmul_test, ascend910A_case_18)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto tensor_1_desc_t = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND, {6, 1, 2}, 0, {1, 3, 2}).ValueRange(-2, 2);

    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto tensor_2_desc_t = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND, {12, 1, 3}, 0, {1, 4, 3})
                               .ValueRange(-2, 2);

    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
}

// 910 Fp32 16notAligin Nd
TEST_F(l2_batch_matmul_test, ascend910A_case_22)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto tensor_1_desc_t = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {6, 1, 2}, 0, {1, 3, 2}).ValueRange(-2, 2);

    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto tensor_2_desc_t = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND, {12, 1, 3}, 0, {1, 4, 3}).ValueRange(-2, 2);

    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;

    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, case_nz_mat2_k_axis_1)
{
    auto tensor_1_desc = TensorDesc({1, 2, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_2_desc = TensorDesc({1, 1, 4}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, case_out_shape_mismatch)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto out_tensor_desc = TensorDesc({1, 2, 5}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, case_self_nz_format)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, case_weightnz_dtype_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({8, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_2_desc = TensorDesc({8, 32, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto out_tensor_desc = TensorDesc({8, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnBatchMatMulWeightNz, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                        cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, case_weightnz_out_dtype_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({8, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_2_desc = TensorDesc({8, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto out_tensor_desc = TensorDesc({8, 16, 64}, ACL_BF16, ACL_FORMAT_ND);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnBatchMatMulWeightNz, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                        cube_math_type);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 910 Fp32 16Aligin Nd
TEST_F(l2_batch_matmul_test, ascend910A_case_23)
{
    auto tensor_1_desc = TensorDesc({16, 16, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto tensor_1_desc_t = TensorDesc({16, 16, 32}, ACL_FLOAT, ACL_FORMAT_ND, {512, 1, 16}, 0, {16, 32, 16})
                               .ValueRange(-2, 2);

    auto tensor_2_desc = TensorDesc({16, 32, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto tensor_2_desc_t = TensorDesc({16, 32, 64}, ACL_FLOAT, ACL_FORMAT_ND, {2048, 1, 32}, 0, {16, 64, 32})
                               .ValueRange(-2, 2);

    auto out_tensor_desc = TensorDesc({16, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
}

// 910B Fp32 Nd
TEST_F(l2_batch_matmul_test, ascend910B2_case_24)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_1_desc_t = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {6, 1, 2}, 0, {1, 3, 2}).ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc_t = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND, {12, 1, 3}, 0, {1, 4, 3}).ValueRange(0, 2);

    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2).Precision(0.0001, 0.0001);
    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
}

// 910B Fp16 Nd  IsNdToNzOnTheFly = true,
TEST_F(l2_batch_matmul_test, ascend910B2_case_28)
{
    auto tensor_1_desc = TensorDesc({1, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_1_desc_t = TensorDesc({1, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND, {512, 1, 16}, 0, {1, 32, 16})
                               .ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc_t = TensorDesc({1, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {2048, 1, 32}, 0, {1, 64, 32})
                               .ValueRange(0, 2);

    auto out_tensor_desc = TensorDesc({1, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
}

// 910B Fp16 Nd  IsNdToNzOnTheFly = false,
TEST_F(l2_batch_matmul_test, ascend910B2_case_32)
{
    auto tensor_1_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_1_desc_t = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND, {12, 1, 3}, 0, {1, 4, 3}).ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({1, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc_t = TensorDesc({1, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND, {20, 1, 4}, 0, {1, 5, 4}).ValueRange(0, 2);

    auto out_tensor_desc = TensorDesc({1, 3, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2).Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
}

TEST_F(l2_batch_matmul_test, case_36)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, case_37)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, test_aligned_fp32_false_true_1D_storage_shape)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({864, 49, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_t_desc = TensorDesc({864, 32, 49}, ACL_FLOAT, ACL_FORMAT_ND, {1568, 1, 32}, 0, {1354752});
    TensorDesc out_desc = TensorDesc({864, 49, 49}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc, b_t_desc), OUTPUT(out_desc), cube_math_type);

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, test_null_tensor)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({2, 4, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({2, 0, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({2, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND);

    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc, b_desc), OUTPUT(out_desc), cube_math_type);

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_case_40)
{
    auto tensor_1_desc = TensorDesc({128, 128, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_1_desc_t = TensorDesc({128, 128, 128}, ACL_FLOAT16, ACL_FORMAT_ND, {16384, 1, 128}, 0, {2097152})
                               .ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({128, 128, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc_t = TensorDesc({128, 128, 128}, ACL_FLOAT16, ACL_FORMAT_ND, {16384, 1, 128}, 0, {2097152})
                               .ValueRange(0, 2);

    auto out_tensor_desc = TensorDesc({128, 128, 128}, ACL_FLOAT16, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
}

// shape < 2
TEST_F(l2_batch_matmul_test, case_41)
{
    auto tensor_1_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, cubeMathType_0_fp16_fp16)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_4_fp16_fp16)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 4; // 会路由到0
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_1_fp16_fp16)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_2_fp16_fp16)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 2;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_3_fp16_fp16)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 3;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 3;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_1_fp32_fp16)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_2_fp32_fp16)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 2;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_1_fp16_fp32)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_2_fp16_fp32)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 2;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_1_fp32_fp32)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_2_fp32_fp32)
{
    auto tensor_1_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 2;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, cubeMathType_2_fp16_fp16_fp32)
{
    auto tensor_1_desc = TensorDesc({1, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 32, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({1, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 2;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_fp32_bmm_V3)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({2400, 4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc_t = TensorDesc({2400, 8, 128}, ACL_FLOAT, ACL_FORMAT_ND, {1024, 1, 8}, 0, {2457600});
    TensorDesc out_desc = TensorDesc({2400, 4, 128}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc, b_desc_t), OUTPUT(out_desc), math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_fp32_bmm_V2_with_a_trans)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc_t = TensorDesc({16, 16, 32}, ACL_FLOAT, ACL_FORMAT_ND, {512, 1, 16}, 0, {8192});
    TensorDesc b_desc = TensorDesc({16, 32, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16, 8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_res = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc_t, b_desc), OUTPUT(out_desc), math_type);
    aclRet = ut_res.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_self_bf16_mat2_dtype_not_matched)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc_t = TensorDesc({16, 16, 32}, ACL_BF16, ACL_FORMAT_ND, {512, 1, 16}, 0, {8192});
    TensorDesc b_desc = TensorDesc({16, 32, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16, 8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 0;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_res = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc_t, b_desc), OUTPUT(out_desc), math_type);
    aclRet = ut_res.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_self_bf16_out_dtype_not_matched)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc_t = TensorDesc({16, 16, 32}, ACL_BF16, ACL_FORMAT_ND, {512, 1, 16}, 0, {8192});
    TensorDesc b_desc = TensorDesc({16, 32, 8}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({16, 16, 8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 0;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_res = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc_t, b_desc), OUTPUT(out_desc), math_type);
    aclRet = ut_res.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_fp32_bmm_al1_fullload_boundary)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({1, 256, 256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({48, 256, 256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({48, 256, 256}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_res = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc, b_desc), OUTPUT(out_desc), math_type);
    aclRet = ut_res.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_fp16_bmm_al1_fullload_boundary)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({1, 256, 512}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({48, 512, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({48, 256, 256}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_res = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc, b_desc), OUTPUT(out_desc), math_type);
    aclRet = ut_res.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_fp16_bmm_multi_batch_unaligned)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({219277, 16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({219277, 16, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({219277, 16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_res = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc, b_desc), OUTPUT(out_desc), math_type);
    aclRet = ut_res.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_fp32_bmm_multi_batch_AL1_full_load)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({1500, 1, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1500, 128, 512}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({1500, 1, 512}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_res = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc, b_desc), OUTPUT(out_desc), math_type);
    aclRet = ut_res.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_fp32_bmm_bl1_fullload_boundary)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({48, 256, 256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1, 256, 256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({48, 256, 256}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_res = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc, b_desc), OUTPUT(out_desc), math_type);
    aclRet = ut_res.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_fp16_bmm_bl1_fullload_boundary)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({48, 256, 512}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({1, 512, 256}, ACL_FLOAT16, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({48, 256, 256}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_res = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc, b_desc), OUTPUT(out_desc), math_type);
    aclRet = ut_res.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_test_dtype_promotion_of_mix_bf16_fp32)
{
    // 使用**Desc描述host api输入输出
    TensorDesc a_desc = TensorDesc({48, 256, 512}, ACL_BF16, ACL_FORMAT_ND);
    TensorDesc b_desc = TensorDesc({48, 512, 256}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({48, 256, 256}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_res = OP_API_UT(aclnnBatchMatMul, INPUT(a_desc, b_desc), OUTPUT(out_desc), math_type);
    aclRet = ut_res.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_bf16_0)
{
    auto tensor_1_desc = TensorDesc({4096, 128, 9}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_1_desc_t = TensorDesc({4096, 128, 9}, ACL_BF16, ACL_FORMAT_ND, {1152, 1, 128}, 0, {4096, 9, 128})
                               .ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({4096, 9, 8}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc_t = TensorDesc({4096, 9, 8}, ACL_BF16, ACL_FORMAT_ND, {72, 1, 9}, 0, {4096, 8, 9})
                               .ValueRange(0, 2);

    auto out_tensor_desc = TensorDesc({4096, 128, 8}, ACL_BF16, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_bf16_1)
{
    auto tensor_1_desc = TensorDesc({2048, 2, 64}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_1_desc_t = TensorDesc({2048, 2, 64}, ACL_BF16, ACL_FORMAT_ND, {128, 1, 2}, 0, {2048, 64, 2})
                               .ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({2048, 64, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc_t = TensorDesc({2048, 64, 3}, ACL_BF16, ACL_FORMAT_ND, {192, 1, 64}, 0, {2048, 3, 64})
                               .ValueRange(0, 2);

    auto out_tensor_desc = TensorDesc({2048, 2, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2).Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_bf16_2)
{
    auto tensor_1_desc = TensorDesc({3072, 1, 300}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_1_desc_t = TensorDesc({3072, 1, 300}, ACL_BF16, ACL_FORMAT_ND, {300, 1, 1}, 0, {3072, 300, 1})
                               .ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({3072, 300, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc_t = TensorDesc({3072, 300, 16}, ACL_BF16, ACL_FORMAT_ND, {4800, 1, 300}, 0, {3072, 16, 300})
                               .ValueRange(0, 2);

    auto
        out_tensor_desc = TensorDesc({3072, 1, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2).Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_bf16_3)
{
    auto tensor_1_desc = TensorDesc({3072, 1, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_1_desc_t = TensorDesc({3072, 1, 16}, ACL_BF16, ACL_FORMAT_ND, {16, 1, 1}, 0, {3072, 16, 1})
                               .ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({3072, 16, 60}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc_t = TensorDesc({3072, 16, 60}, ACL_BF16, ACL_FORMAT_ND, {960, 1, 16}, 0, {3072, 60, 16})
                               .ValueRange(0, 2);

    auto
        out_tensor_desc = TensorDesc({3072, 1, 60}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2).Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_bf16_4)
{
    auto tensor_1_desc = TensorDesc({8, 1536, 2048}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({8, 2048, 7680}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto out_tensor_desc = TensorDesc({8, 1536, 7680}, ACL_BF16, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_fp32_0)
{
    auto tensor_1_desc = TensorDesc({3000, 1, 1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_1_desc_t = TensorDesc({3000, 1, 1024}, ACL_FLOAT, ACL_FORMAT_ND, {1024, 1, 1}, 0, {3000, 1024, 1})
                               .ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({3000, 1024, 128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc_t = TensorDesc({3000, 1024, 128}, ACL_FLOAT, ACL_FORMAT_ND, {131072, 1, 1024}, 0,
                                      {3000, 128, 1024})
                               .ValueRange(0, 2);

    auto out_tensor_desc = TensorDesc({3000, 1, 128}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, dav3510_test_bmm2mm)
{
    auto tensor_1_desc = TensorDesc({69, 16, 224}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 224, 112}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({69, 16, 112}, ACL_FLOAT16, ACL_FORMAT_ND)
                               .ValueRange(-2, 2)
                               .Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, dav3510_test_bmm2m)
{
    auto tensor_1_desc = TensorDesc({2400, 4, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({2400, 1, 976}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto
        out_tensor_desc = TensorDesc({2400, 4, 976}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, dav3510_test_bmm2m_N1)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto tensor_1_desc = TensorDesc({2400, 20, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({2400, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({2400, 20, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 1;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, dav3510_fp16_fp16_fp32_output)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto tensor_1_desc = TensorDesc({8, 10, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({8, 16, 20}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 20}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, dav3510_bf16_bf16_fp32_output)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto tensor_1_desc = TensorDesc({8, 10, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({8, 16, 20}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 20}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.005, 0.005);
    int8_t cube_math_type = 0;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_bf16_5)
{
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({8, 1, 20}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto out_tensor_desc = TensorDesc({8, 10, 20}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2).Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend910B2_bf16_6)
{
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);

    auto
        out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2).Precision(0.0001, 0.0001);

    int8_t math_type = 1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 接口整改异常用例 - dav_3510
TEST_F(l2_batch_matmul_test, batch_matmul_dav3510_FP32_FP32_FP16FP32_KEEP_DTYPE)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = -1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_dav3510_FP32_FP16_FP16FP32_KEEP_DTYPE)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = -1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_dav3510_FP32_BF16_FP16FP32_KEEP_DTYPE)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = -1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_dav3510_FP16_FP16_FP16FP32_KEEP_DTYPE)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = -1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_dav3510_FP16_BF16_FP16FP32_KEEP_DTYPE)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = -1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_dav3510_BF16_BF16_FP16FP32_KEEP_DTYPE)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = -1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 接口整改异常用例 - 310
TEST_F(l2_batch_matmul_test, batch_matmul_310_FP32_FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = 0;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_310_FP32_FP16_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = 0;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_310_FP32_FP32_USE_HF32)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = 3;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_310_FP32_FP16_USE_HF32)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = 3;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_310_FP32_FP32_FP16FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = -1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_310_FP32_FP16_FP16FP32_KEEP_DTYPE)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310);
    auto tensor_1_desc = TensorDesc({8, 10, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto tensor_2_desc = TensorDesc({8, 1, 5000}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto out_tensor_desc = TensorDesc({8, 10, 5000}, ACL_FLOAT, ACL_FORMAT_ND)
                               .ValueRange(0, 2)
                               .Precision(0.0001, 0.0001);
    int8_t cube_math_type = -1;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    cube_math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_fp16_fp16_fp32_keep_dtype_aligned)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({8, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({8, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({8, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_bf16_bf16_fp32_keep_dtype_aligned)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({8, 16, 32}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({8, 32, 64}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({8, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_fp16_fp16_fp32_keep_dtype_not_aligned)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({3, 5, 7}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 7, 9}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({3, 5, 9}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_bf16_bf16_fp32_keep_dtype_not_aligned)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({3, 5, 7}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({3, 7, 9}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({3, 5, 9}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_fp16_fp16_fp32_use_hf32)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({4, 32, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({4, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = USE_HF32;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_bf16_bf16_fp32_use_hf32)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({4, 16, 32}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({4, 32, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({4, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = USE_HF32;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_fp16_fp16_fp32_allow_fp32_down_precision)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({4, 32, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({4, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_bf16_bf16_fp32_allow_fp32_down_precision)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({4, 16, 32}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({4, 32, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({4, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_fp16_fp16_fp32_large_batch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({128, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({128, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({128, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_bf16_bf16_fp32_large_batch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({128, 16, 32}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({128, 32, 64}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({128, 16, 64}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_fp16_fp16_fp32_batch_broadcast)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 32, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({4, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_bf16_bf16_fp32_batch_broadcast)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({4, 16, 32}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({1, 32, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({4, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_fp16_fp16_fp32_k1_special)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({4, 16, 1}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({4, 1, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({4, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_bf16_bf16_fp32_k1_special)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({4, 16, 1}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({4, 1, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({4, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_fp16_fp16_fp32_empty_tensor)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({2, 0, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({2, 4, 5}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({2, 0, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    int8_t cube_math_type = KEEP_DTYPE;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc), cube_math_type);

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_fp16_fp16_fp32_transpose)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_1_desc_t = TensorDesc({4, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND, {512, 1, 16}, 0, {4, 32, 16})
                               .ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({4, 32, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc_t = TensorDesc({4, 32, 16}, ACL_FLOAT16, ACL_FORMAT_ND, {64, 1, 32}, 0, {4, 16, 32})
                               .ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({4, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);

    int8_t math_type = KEEP_DTYPE;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, batch_matmul_16in32out_bf16_bf16_fp32_transpose)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    auto tensor_1_desc = TensorDesc({4, 16, 32}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_1_desc_t = TensorDesc({4, 16, 32}, ACL_BF16, ACL_FORMAT_ND, {512, 1, 16}, 0, {4, 32, 16})
                               .ValueRange(-2, 2);
    auto tensor_2_desc = TensorDesc({4, 32, 16}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto tensor_2_desc_t = TensorDesc({4, 32, 16}, ACL_BF16, ACL_FORMAT_ND, {64, 1, 32}, 0, {4, 16, 32})
                               .ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc({4, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);

    int8_t math_type = KEEP_DTYPE;
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = 0;
    auto ut_false_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc), OUTPUT(out_tensor_desc),
                                    math_type);
    aclRet = ut_false_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_false = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_true_false.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_false_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                   math_type);
    aclRet = ut_false_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    auto ut_true_true = OP_API_UT(aclnnBatchMatMul, INPUT(tensor_1_desc_t, tensor_2_desc_t), OUTPUT(out_tensor_desc),
                                  math_type);
    aclRet = ut_true_true.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, aclnnBatchMatMulExecute)
{
    auto self = TensorDesc({2, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr();
    auto mat2 = TensorDesc({2, 128, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr();
    auto out = TensorDesc({2, 64, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr();
    int8_t cubeMathType = ALLOW_FP32_DOWN_PRECISION;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnBatchMatMulGetWorkspaceSize(self, mat2, out, cubeMathType, &workspaceSize, &executor);
    EXPECT_TRUE(ret == ACLNN_SUCCESS || ret == ACLNN_ERR_INNER_NULLPTR);
    if (executor != nullptr) {
        delete executor;
    }
}

TEST_F(l2_batch_matmul_test, aclnnBatchMatMulWeightNzExecute)
{
    auto self = TensorDesc({2, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr();
    auto mat2 = TensorDesc({2, 128, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr();
    auto out = TensorDesc({2, 64, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclTypeRawPtr();
    int8_t cubeMathType = ALLOW_FP32_DOWN_PRECISION;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnBatchMatMulWeightNzGetWorkspaceSize(self, mat2, out, cubeMathType, &workspaceSize, &executor);
    EXPECT_TRUE(ret == ACLNN_SUCCESS || ret == ACLNN_ERR_INNER_NULLPTR || ret == ACLNN_ERR_PARAM_INVALID);
    if (executor != nullptr) {
        delete executor;
    }
}

// Direct L0 tests exercise output formats and shape inference failures.
#include <cstdint>
#include "opdev/op_executor.h"

#include "../../../op_api/batch_matmul.cpp"

using namespace l0op;

namespace {

aclTensor* MakeTensor(aclOpExecutor* executor, const std::initializer_list<int64_t>& dims, op::DataType dtype,
                      op::Format format)
{
    return executor->AllocTensor(op::Shape(dims), dtype, format);
}

constexpr int64_t kOpImplModeDefault = 0x1; // 与 GetBatchMatmulOpInfo 对 FP16 输入的默认取值一致

} // namespace

class BatchMatmulL0OpDirectTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "BatchMatmulL0OpDirectTest SetUp" << endl; }

    static void TearDownTestCase() { cout << "BatchMatmulL0OpDirectTest TearDown" << endl; }

    // BatchMatMulNzFp162Fp16：FP16 入 NZ，输出 FP16/FRACTAL_NZ
    void TestNzFp162Fp16MainPath(bool adj)
    {
        auto uniqueExecutor = CREATE_EXECUTOR();
        ASSERT_NE(uniqueExecutor.get(), nullptr);
        auto* executor = uniqueExecutor.get();
        // K=128：非转置 x1 为 {b, m=64, k=128}，转置后为 {b, k=128, m=64}
        auto* x1 = adj ? MakeTensor(executor, {2, 128, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ) :
                         MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
        auto* x2 = adj ? MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ) :
                         MakeTensor(executor, {2, 128, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
        ASSERT_NE(x1, nullptr);
        ASSERT_NE(x2, nullptr);
        auto* out = BatchMatMulNzFp162Fp16(x1, x2, nullptr, nullptr, adj, adj, false, kOpImplModeDefault, executor);
        ASSERT_NE(out, nullptr);
        EXPECT_EQ(out->GetDataType(), op::DataType::DT_FLOAT16);
        EXPECT_EQ(out->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
        EXPECT_EQ(out->GetViewShape(), op::Shape({2, 64, 64}));
    }

    // BatchMatMulNdFp162Fp32：FP16 入 ND，输出 FP32/ND
    void TestNdFp162Fp32MainPath(bool adj)
    {
        auto uniqueExecutor = CREATE_EXECUTOR();
        ASSERT_NE(uniqueExecutor.get(), nullptr);
        auto* executor = uniqueExecutor.get();
        auto* x1 = adj ? MakeTensor(executor, {2, 128, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND) :
                         MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
        auto* x2 = adj ? MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND) :
                         MakeTensor(executor, {2, 128, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
        ASSERT_NE(x1, nullptr);
        ASSERT_NE(x2, nullptr);
        auto* out = BatchMatMulNdFp162Fp32(x1, x2, nullptr, nullptr, adj, adj, false, kOpImplModeDefault, executor);
        ASSERT_NE(out, nullptr);
        EXPECT_EQ(out->GetDataType(), op::DataType::DT_FLOAT);
        EXPECT_EQ(out->GetStorageFormat(), op::Format::FORMAT_ND);
        EXPECT_EQ(out->GetViewShape(), op::Shape({2, 64, 64}));
    }

    // BatchMatMulNzFp162Fp32：FP16 入 NZ，输出 FP32/FRACTAL_NZ
    void TestNzFp162Fp32MainPath(bool adj)
    {
        auto uniqueExecutor = CREATE_EXECUTOR();
        ASSERT_NE(uniqueExecutor.get(), nullptr);
        auto* executor = uniqueExecutor.get();
        auto* x1 = adj ? MakeTensor(executor, {2, 128, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ) :
                         MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
        auto* x2 = adj ? MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ) :
                         MakeTensor(executor, {2, 128, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
        ASSERT_NE(x1, nullptr);
        ASSERT_NE(x2, nullptr);
        auto* out = BatchMatMulNzFp162Fp32(x1, x2, nullptr, nullptr, adj, adj, false, kOpImplModeDefault, executor);
        ASSERT_NE(out, nullptr);
        EXPECT_EQ(out->GetDataType(), op::DataType::DT_FLOAT);
        EXPECT_EQ(out->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
        EXPECT_EQ(out->GetViewShape(), op::Shape({2, 64, 64}));
    }
};

TEST_F(BatchMatmulL0OpDirectTest, L0_NzFp162Fp16_MainPath) { TestNzFp162Fp16MainPath(false); }

TEST_F(BatchMatmulL0OpDirectTest, L0_NzFp162Fp16_MainPathAdj) { TestNzFp162Fp16MainPath(true); }

TEST_F(BatchMatmulL0OpDirectTest, L0_NdFp162Fp32_MainPath) { TestNdFp162Fp32MainPath(false); }

TEST_F(BatchMatmulL0OpDirectTest, L0_NdFp162Fp32_MainPathAdj) { TestNdFp162Fp32MainPath(true); }

TEST_F(BatchMatmulL0OpDirectTest, L0_NzFp162Fp32_MainPath) { TestNzFp162Fp32MainPath(false); }

TEST_F(BatchMatmulL0OpDirectTest, L0_NzFp162Fp32_MainPathAdj) { TestNzFp162Fp32MainPath(true); }

// 异常分支：INFER_SHAPE 失败 -> return nullptr

// K 维不一致（128 vs 100）触发 INFER_SHAPE 失败
TEST_F(BatchMatmulL0OpDirectTest, L0_NzFp162Fp16_InferShapeFail)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* x1 = MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    auto* x2 = MakeTensor(executor, {2, 100, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    auto* out = BatchMatMulNzFp162Fp16(x1, x2, nullptr, nullptr, false, false, false, kOpImplModeDefault, executor);
    EXPECT_EQ(out, nullptr);
}

// K 维不一致触发 INFER_SHAPE 失败
TEST_F(BatchMatmulL0OpDirectTest, L0_NdFp162Fp32_InferShapeFail)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* x1 = MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* x2 = MakeTensor(executor, {2, 100, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    auto* out = BatchMatMulNdFp162Fp32(x1, x2, nullptr, nullptr, false, false, false, kOpImplModeDefault, executor);
    EXPECT_EQ(out, nullptr);
}

// 批维不可广播（2 vs 3）触发 INFER_SHAPE 失败
TEST_F(BatchMatmulL0OpDirectTest, L0_NzFp162Fp32_InferShapeFail)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* x1 = MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    auto* x2 = MakeTensor(executor, {3, 128, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    auto* out = BatchMatMulNzFp162Fp32(x1, x2, nullptr, nullptr, false, false, false, kOpImplModeDefault, executor);
    EXPECT_EQ(out, nullptr);
}

// Test the dispatch helpers with scoped overrides for architecture and core counts.
#include <cstdint>
#include <dlfcn.h>
#include "opdev/platform.h"
#include "opdev/common_types.h"
#include "opdev/format_utils.h"
#include "opdev/op_executor.h"
#include "../../../op_api/aclnn_baddbmm.h"

// The direct tests use a no-op Contiguous stub. Keep that bias conversion local so the
// public Baddbmm tests still materialize strided bias views through the shared library.
namespace Ops::NN {
__attribute__((visibility("hidden"))) bool ContiguousAndCastBias(const aclTensor*& contiguousInput,
                                                                 const aclTensor*& castOut, op::DataType dtype,
                                                                 aclOpExecutor* executor);
} // namespace Ops::NN

// Hide the local stubs so that they do not override the operators used by the public API.
namespace l0op {
__attribute__((visibility("hidden"))) const aclTensor* Cast(const aclTensor* self, op::DataType dstDtype,
                                                            aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Contiguous(const aclTensor* x, aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Fill(const aclTensor* dims, const aclTensor* value,
                                                            const aclIntArray* outShape, aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Mul(const aclTensor* self, const aclTensor* other,
                                                           aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* ReFormat(const aclTensor* x, const op::Format& format,
                                                                aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Reshape(const aclTensor* x, const op::Shape& shape,
                                                               aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Reshape(const aclTensor* x, const aclIntArray* shape,
                                                               aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* TransData(const aclTensor* x, op::Format dstPrimaryFormat,
                                                                 int64_t groups, aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* Transpose(const aclTensor* x, const aclIntArray* perm,
                                                                 aclOpExecutor* executor);
__attribute__((visibility("hidden"))) const aclTensor* ViewCopy(const aclTensor* x, const aclTensor* y,
                                                                aclOpExecutor* executor);
__attribute__((visibility("hidden"))) bool BmmCheckHitV3Shape(const aclTensor* x1, const aclTensor* x2,
                                                              const aclTensor* bias, const bool adjX1, const bool adjX2,
                                                              op::Format self_format, op::Format mat2_format,
                                                              const bool enableFp16Bf16InFp32Out);
__attribute__((visibility("hidden"))) bool MmCheckHitV3Shape(const aclTensor* x1, const aclTensor* x2,
                                                             const aclTensor* bias, const bool transposeX1,
                                                             const bool transposeX2, op::Format mat2_format,
                                                             bool supportSplitK);
} // namespace l0op

// 上述 hidden 首声明之后的头文件重复声明继承 hidden 可见性
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transdata.h"
#include "level0/fill.h"
#include "level0/mul.h"
#include "../../../op_api/matmul_v2tov3.h"

namespace l0op {
const aclTensor* Cast(const aclTensor* self, op::DataType, aclOpExecutor*) { return self; }
const aclTensor* Contiguous(const aclTensor* x, aclOpExecutor*) { return x; }
const aclTensor* Fill(const aclTensor*, const aclTensor*, const aclIntArray*, aclOpExecutor*) { return nullptr; }
const aclTensor* Mul(const aclTensor*, const aclTensor*, aclOpExecutor*) { return nullptr; }
const aclTensor* ReFormat(const aclTensor* x, const op::Format& format, aclOpExecutor*)
{
    // 用例仅对已是目标格式的张量调用（ND->ND），语义等价直通；空入参直通空
    return (x != nullptr && x->GetStorageFormat() == format) ? x : nullptr;
}
const aclTensor* Reshape(const aclTensor* x, const op::Shape& shape, aclOpExecutor* executor)
{
    // 连续张量的同元素数形状重排等价于零偏移视图；与真实实现一致地处理 -1 维推断
    op::Shape out = shape;
    int64_t known = 1;
    int64_t inferIdx = -1;
    for (size_t i = 0; i < out.GetDimNum(); i++) {
        if (out.GetDim(i) == -1) {
            inferIdx = static_cast<int64_t>(i);
        } else {
            known *= out.GetDim(i);
        }
    }
    if (inferIdx >= 0) {
        out.SetDim(inferIdx, x->GetViewShape().GetShapeSize() / known);
    }
    return executor->CreateView(x, out, 0);
}
const aclTensor* Reshape(const aclTensor* x, const aclIntArray* shape, aclOpExecutor* executor)
{
    // aclIntArray 为不透明类型，无法在本 TU 读取元素；经 dlsym 转发至 LD_PRELOAD 的
    // libopapi_math.so 中真实实现（本桩为 hidden 符号，不在动态符号表，不会被 dlsym 命中，无递归风险）
    using ReshapeFn = const aclTensor* (*)(const aclTensor*, const aclIntArray*, aclOpExecutor*);
    static ReshapeFn realReshape = reinterpret_cast<ReshapeFn>(
        dlsym(RTLD_DEFAULT, "_ZN4l0op7ReshapeEPK9aclTensorPK11aclIntArrayP13aclOpExecutor"));
    if (realReshape == nullptr) {
        return nullptr;
    }
    return realReshape(x, shape, executor);
}
const aclTensor* TransData(const aclTensor* x, op::Format dstPrimaryFormat, int64_t, aclOpExecutor*)
{
    return (x != nullptr && x->GetStorageFormat() == dstPrimaryFormat) ? x : nullptr;
}
const aclTensor* Transpose(const aclTensor*, const aclIntArray*, aclOpExecutor*) { return nullptr; }
const aclTensor* ViewCopy(const aclTensor*, const aclTensor*, aclOpExecutor*) { return nullptr; }
bool BmmCheckHitV3Shape(const aclTensor*, const aclTensor*, const aclTensor*, bool, bool, op::Format, op::Format, bool)
{
    return false;
}
bool MmCheckHitV3Shape(const aclTensor*, const aclTensor*, const aclTensor*, bool, bool, op::Format, bool)
{
    return false;
}
} // namespace l0op

// 先于隔离命名空间补齐 batch_matmul_util.cpp 的 include 列表，使 wrapper 内同名 include 幂等空操作，
// 避免头文件声明被嵌套进隔离命名空间。
#include "runtime/runtime/base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_def.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "../../../op_host/math_util_nn.h"
#include "../../../op_api/transpose_batch_mat_mul.h"

// 仅对本测试文件中直接编译的实现替换 rtGetSocSpec，使容量检查不依赖设备。
// 未登记的 label/key 仍按查询失败处理。公开 API 的运行时调用保持不变。
#include <cstdio>
#include <cstring>

namespace {
int BmmUtRtGetSocSpec(const char* label, const char* key, char* val, unsigned int valLen)
{
    if (label == nullptr || key == nullptr || strcmp(label, "AICoreSpec") != 0) {
        return 1;
    }
    uint32_t size = 0;
    if (strcmp(key, "l0_a_size") == 0) {
        size = 65536U;
    } else if (strcmp(key, "l0_b_size") == 0) {
        size = 65536U;
    } else if (strcmp(key, "l0_c_size") == 0) {
        size = 262144U;
    } else if (strcmp(key, "l1_size") == 0) {
        size = 524288U;
    } else {
        return 1;
    }
    if (val == nullptr || valLen == 0) {
        return 2;
    }
    const int n = snprintf(val, valLen, "%u", size);
    return (n > 0 && static_cast<unsigned int>(n) < valLen) ? 0 : 3;
}
} // namespace

#define rtGetSocSpec BmmUtRtGetSocSpec

#include "../../../op_api/cube_util.cpp"
#include "../../../op_api/matmul.cpp"
#include "../../../op_api/fused_mat_mul.cpp"
#include "../../../op_api/matmul_util.cpp"
#include "../../../op_api/transpose_batch_mat_mul.cpp"

// batch_matmul_util.cpp 与 matmul_util.cpp 的匿名命名空间静态符号同名
// （NUM_TWO/BLOCK_CUBE/SetTensorToNDFormat/CheckAscendCScenario 等），将前者包进命名命名空间隔离；
// 其匿名命名空间成员仍可经 bmm_util_direct_ut:: 限定访问，公开函数经 bmm_util_direct_ut::Ops::NN:: 访问。
namespace bmm_util_direct_ut {
// 预开 wrapper::Ops（直通全局 Ops::Base/Ops::NN）：使 cpp 内 Ops::Base::Ceil* using 声明、
// Ops::NN::IsTranspose* 限定调用与非限定助手调用（NeedEnableFp32Output 等）均可解析；
// cpp 自身 Ops::NN 定义随后重开同一命名空间。
namespace Ops {
using namespace ::Ops;
namespace NN {
using namespace ::Ops::NN;
} // namespace NN
} // namespace Ops
#include "../../../op_api/batch_matmul_util.cpp"
const aclTensor* CallProcessEmptyTensor(const aclTensor* self, const aclTensor* mat2, aclOpExecutor* executor)
{
    return ProcessEmptyTensor(self, mat2, executor);
}
} // namespace bmm_util_direct_ut
#undef rtGetSocSpec // 恢复宏，避免影响本 TU 其余代码

namespace bmmu = bmm_util_direct_ut;            // 匿名命名空间成员别名
namespace bmmunn = bmm_util_direct_ut::Ops::NN; // 隔离命名空间内公开函数别名

using op::NpuArchManager;

namespace {

// RAII 保存/恢复桩平台 AI Core 数，避免用例间相互污染
struct CoreNumGuard {
    explicit CoreNumGuard(uint32_t newNum) : old_(op::GetCurrentPlatformInfoMock().coreNum_)
    {
        op::SetCubeCoreNum(newNum);
    }
    ~CoreNumGuard() { op::SetCubeCoreNum(old_); }
    uint32_t old_;
};

// RAII 保存/恢复桩平台 Vector Core 数，避免用例间相互污染
struct VectorCoreNumGuard {
    explicit VectorCoreNumGuard(uint32_t newNum) : old_(op::GetCurrentPlatformInfoMock().vectorCoreNum_)
    {
        op::SetVectorCoreNum(newNum);
    }
    ~VectorCoreNumGuard() { op::SetVectorCoreNum(old_); }
    uint32_t old_;
};

// 构造 FP16 输入的 MmOpInfo（供 GetBatchMatmulOp 直调分发用例，字段与 GetBatchMatmulOpInfo 对 FP16 的产出对齐）
MmOpInfo MakeFp16MmInfo(op::DataType outDtype, op::Format selfFormat)
{
    MmOpInfo info{};
    info.ori_info.self_dtype = op::DataType::DT_FLOAT16;
    info.ori_info.self_format = selfFormat;
    info.ori_info.mat2_dtype = op::DataType::DT_FLOAT16;
    info.ori_info.mat2_format = op::Format::FORMAT_ND;
    info.ori_info.output_dtype = outDtype;
    info.ori_info.output_format = op::Format::FORMAT_ND;
    info.support_info = info.ori_info;
    info.opImplModeEnum = 0x1;
    return info;
}

// 在连续 storage 上创建指定 viewShape/strides 的非连续视图
const aclTensor* MakeViewTensor(aclOpExecutor* executor, op::DataType dtype, const op::Shape& storageShape,
                                const op::Shape& viewShape, const op::Strides& strides)
{
    auto* storage = executor->AllocTensor(storageShape, dtype, op::Format::FORMAT_ND);
    EXPECT_NE(storage, nullptr);
    return executor->CreateView(storage, viewShape, storageShape, strides, 0);
}

constexpr int8_t kCubeMathKeepDtype = 0; // KEEP_DTYPE
constexpr int8_t kCubeMathUseHf32 = 3;   // USE_HF32

} // namespace

TEST_F(BatchMatmulL0OpDirectTest, Util_GetOutputSize_RejectsUnsupportedRanks)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* vector = MakeTensor(executor, {16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* matrix = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* rankNine = MakeTensor(executor, {1, 1, 1, 1, 1, 1, 1, 16, 16}, op::DataType::DT_FLOAT16,
                                op::Format::FORMAT_ND);
    ASSERT_NE(vector, nullptr);
    ASSERT_NE(matrix, nullptr);
    ASSERT_NE(rankNine, nullptr);

    EXPECT_EQ(bmmu::GetOutputSize(vector, matrix, false, false, executor), nullptr);
    EXPECT_EQ(bmmu::GetOutputSize(matrix, vector, false, false, executor), nullptr);
    EXPECT_EQ(bmmu::GetOutputSize(rankNine, matrix, false, false, executor), nullptr);
    EXPECT_EQ(bmmu::GetOutputSize(matrix, rankNine, false, false, executor), nullptr);
}

TEST_F(BatchMatmulL0OpDirectTest, Util_CheckUnSupportDtype_RejectsMixedHifloat8)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* hifloat8 = MakeTensor(executor, {16, 16}, op::DataType::DT_HIFLOAT8, op::Format::FORMAT_ND);
    auto* float16 = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(hifloat8, nullptr);
    ASSERT_NE(float16, nullptr);

    EXPECT_TRUE(Ops::NN::CheckUnSupportDtype(hifloat8, float16));
    EXPECT_TRUE(Ops::NN::CheckUnSupportDtype(float16, hifloat8));
    EXPECT_FALSE(Ops::NN::CheckUnSupportDtype(hifloat8, hifloat8));
    EXPECT_FALSE(Ops::NN::CheckUnSupportDtype(float16, float16));
}

TEST_F(BatchMatmulL0OpDirectTest, CoefficientsUseExactFloatValues)
{
    for (float value : {0.0F, -0.0F, 1.0e-8F, 1.0F, std::nextafter(1.0F, 0.0F), std::nextafter(1.0F, 2.0F)}) {
        auto scalar = ScalarDesc(value).ToAclType();
        EXPECT_EQ(Ops::NN::IsZeroCoefficient(scalar.get()), value == 0.0F);
        EXPECT_EQ(Ops::NN::IsUnitCoefficient(scalar.get()), value == 1.0F);
    }
    auto roundsToOne = ScalarDesc(1.0 + 1.0e-12).ToAclType();
    EXPECT_TRUE(Ops::NN::IsUnitCoefficient(roundsToOne.get()));
}

TEST_F(BatchMatmulL0OpDirectTest, Util_CheckScaleAddSupport)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(32);
    auto matrix = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto batch = TensorDesc({2, 16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto single = TensorDesc({1, 16, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto nz = TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 1, 16, 16}).ToAclType();
    auto supported = [](const auto& x, const auto& c) {
        return bmmunn::CheckScaleAddSupport(c.get(), x.get(), x.get(), c.get());
    };
    EXPECT_TRUE(supported(matrix, matrix));
    EXPECT_TRUE(supported(batch, batch));
    EXPECT_FALSE(supported(batch, matrix));
    EXPECT_FALSE(supported(batch, single));
    EXPECT_FALSE(supported(nz, matrix));
}

// SetTensorToNDFormat

// storage 格式非 NZ/ND（NCHW）时三种格式均被改写为 ND
TEST_F(BatchMatmulL0OpDirectTest, Util_SetTensorToNDFormat_NCHWToND)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* tensor = MakeTensor(uniqueExecutor.get(), {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_NCHW);
    ASSERT_NE(tensor, nullptr);
    auto* result = bmmu::SetTensorToNDFormat(tensor);
    EXPECT_EQ(result, tensor);
    EXPECT_EQ(result->GetStorageFormat(), op::Format::FORMAT_ND);
    EXPECT_EQ(result->GetViewFormat(), op::Format::FORMAT_ND);
    EXPECT_EQ(result->GetOriginalFormat(), op::Format::FORMAT_ND);
}

// ND / NZ 两种格式直通不改写
TEST_F(BatchMatmulL0OpDirectTest, Util_SetTensorToNDFormat_NdAndNzUnchanged)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* ndTensor = MakeTensor(uniqueExecutor.get(), {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* nzTensor = MakeTensor(uniqueExecutor.get(), {2, 64, 128}, op::DataType::DT_FLOAT16,
                                op::Format::FORMAT_FRACTAL_NZ);
    ASSERT_NE(ndTensor, nullptr);
    ASSERT_NE(nzTensor, nullptr);
    EXPECT_EQ(bmmu::SetTensorToNDFormat(ndTensor)->GetStorageFormat(), op::Format::FORMAT_ND);
    EXPECT_EQ(bmmu::SetTensorToNDFormat(nzTensor)->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
}

// CheckShapeEqualToMul

// batch>=128、n 不在 (32/dataSize, 256/dataSize] 区间、非 1、UB 容量满足、n 非 256B 对齐 -> true
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckShapeEqualToMul_AllPass_True)
{
    // alignM=16, alignN=16: (16+16+16*16)*2=576 <= 253952; 8%128=8 != 0
    EXPECT_TRUE(bmmu::CheckShapeEqualToMul(16, 8, 128, 2, 16));
}

// alignM+alignN+alignM*alignN 超出 UB 容量 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckShapeEqualToMul_UbOverflow_False)
{
    // n=1280 跳过区间分支; (512+1280+512*1280)*2 远超 UB
    EXPECT_FALSE(bmmu::CheckShapeEqualToMul(512, 1280, 128, 2, 16));
}

// n 为 256B 对齐（n % (256/dataSize) == 0，且 n>256/dataSize 跳过区间分支）-> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckShapeEqualToMul_NAligned256B_False)
{
    EXPECT_FALSE(bmmu::CheckShapeEqualToMul(16, 256, 128, 2, 16));
}

// GetBatchMatmulOp FP16/BF16 分发尾

// FP16 入、FP16 出、self_format=NZ -> BatchMatMulNzFp162Fp16
TEST_F(BatchMatmulL0OpDirectTest, Util_GetBatchMatmulOp_Fp16NzToFp16Nz)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* x1 = MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    auto* x2 = MakeTensor(executor, {2, 128, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    auto info = MakeFp16MmInfo(op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    auto* out = bmmu::GetBatchMatmulOp(x1, x2, nullptr, info, false, false, false, executor, false);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDataType(), op::DataType::DT_FLOAT16);
    EXPECT_EQ(out->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
}

// FP16 入、FP32 出、self_format=ND，且 arch 非 2201（bmm16In32OutRorA2 不拦截）-> BatchMatMulNdFp162Fp32
TEST_F(BatchMatmulL0OpDirectTest, Util_GetBatchMatmulOp_Fp16NdToFp32Nd_ArchNot2201)
{
    NpuArchManager archManager(NpuArch::DAV_1001);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* x1 = MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* x2 = MakeTensor(executor, {2, 128, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    auto info = MakeFp16MmInfo(op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* out = bmmu::GetBatchMatmulOp(x1, x2, nullptr, info, false, false, false, executor, false);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDataType(), op::DataType::DT_FLOAT);
    EXPECT_EQ(out->GetStorageFormat(), op::Format::FORMAT_ND);
    EXPECT_EQ(out->GetViewShape(), op::Shape({2, 64, 64}));
}

// FP16 入、FP32 出、self_format=NZ -> BatchMatMulNzFp162Fp32
TEST_F(BatchMatmulL0OpDirectTest, Util_GetBatchMatmulOp_Fp16NzToFp32Nz)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* x1 = MakeTensor(executor, {2, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    auto* x2 = MakeTensor(executor, {2, 128, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_FRACTAL_NZ);
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    auto info = MakeFp16MmInfo(op::DataType::DT_FLOAT, op::Format::FORMAT_FRACTAL_NZ);
    auto* out = bmmu::GetBatchMatmulOp(x1, x2, nullptr, info, false, false, false, executor, false);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDataType(), op::DataType::DT_FLOAT);
    EXPECT_EQ(out->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
}

// CheckTransNonContiguousShapeSupport

// L0 装不下整批但 L1 可容纳，且批负载均衡率 < 0.8 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckTransNonContig_L0NotFit_BalanceLow_False)
{
    CoreNumGuard coreGuard(16);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    // m=320,k=64,n=128: L0a 溢出(81920>65536)、L1 满足；iterBatchL1=4, avg=81/16, max=8, rate=0.63<0.8
    auto* self = MakeTensor(executor, {81, 320, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {81, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckTransNonContiguousShapeSupport(self, mat2, nullptr));
}

// L0 装不下但均衡率达标，且单缓冲 L0C 仍可容纳 -> true
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckTransNonContig_L0NotFit_BalanceOk_True)
{
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    // m=192,k=64,n=192(fp16): L0c 双缓冲溢出(192*192*4*2=294912>262144)，但单缓冲 L0CNoDB=1>=1;
    // L0a=L0b=49152<=65536, L1=98304<=524288; iterBatchL1=5, avg=32, max=35, rate=0.914>=0.8
    auto* self = MakeTensor(executor, {256, 192, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {256, 64, 192}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_TRUE(bmmu::CheckTransNonContiguousShapeSupport(self, mat2, nullptr));
}

// L0 装不下且均衡率达标，但单缓冲 L0C 也容纳不下一批 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckTransNonContig_L0CNoDBOverflow_False)
{
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    // m=512,k=128,n=512(fp16): L0a 溢出、L1 满足、均衡率 1.0，但 L0CNoDB=0(<1)
    auto* self = MakeTensor(executor, {256, 512, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {256, 128, 512}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckTransNonContiguousShapeSupport(self, mat2, nullptr));
}

// CheckMergeBatchNonContiguousShapeSupport

// 默认 adj（false,false）全约束满足 -> true（含 rtGetSocSpec 与 L0 容量检查）
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckMergeBatch_Fit_True_DefaultAdj)
{
    CoreNumGuard coreGuard(2);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {128, 16, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {128, 64, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_TRUE(bmmu::CheckMergeBatchNonContiguousShapeSupport(self, mat2, nullptr, false, false, kCubeMathKeepDtype));
}

// adjX1=true 且 m>1 时 tempAlignM 走 4*CeilAlign(m,16) 分支 -> true
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckMergeBatch_Fit_True_AdjX1)
{
    CoreNumGuard coreGuard(2);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {128, 16, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {128, 64, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_TRUE(bmmu::CheckMergeBatchNonContiguousShapeSupport(self, mat2, nullptr, true, true, kCubeMathKeepDtype));
}

// adjX1=false 且 adjX2=true 时跳过 minBaseK 对齐分支 -> true
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckMergeBatch_Fit_True_AdjX2Only)
{
    CoreNumGuard coreGuard(2);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {128, 16, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {128, 64, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_TRUE(bmmu::CheckMergeBatchNonContiguousShapeSupport(self, mat2, nullptr, false, true, kCubeMathKeepDtype));
}

// L0c 容量溢出（tempAlignM*tempAlignN*8 > l0cSize）-> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckMergeBatch_L0cOverflow_False)
{
    CoreNumGuard coreGuard(2);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    // m=64,k=64,n=128: tempAlignM=256, tempAlignN=512 -> 256*512*8=1048576 > 262144
    auto* self = MakeTensor(executor, {128, 64, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {128, 64, 128}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckMergeBatchNonContiguousShapeSupport(self, mat2, nullptr, false, false, kCubeMathKeepDtype));
}

// 左右矩阵 batch 维不相等 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckMergeBatch_BatchNotEqual_False)
{
    CoreNumGuard coreGuard(2);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {2, 16, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {4, 64, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckMergeBatchNonContiguousShapeSupport(self, mat2, nullptr, false, false, kCubeMathKeepDtype));
}

// CheckStreamKNonContiguousShapeSupport

// FP32 且未开 HF32 且 K > 200 万 -> false（保精度走基础模板）
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckStreamK_Fp32Keep_LargeK_False)
{
    CoreNumGuard coreGuard(0);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {4, 16, 2000001}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {4, 2000001, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckStreamKNonContiguousShapeSupport(self, mat2, kCubeMathKeepDtype));
}

// K 过小（CeilAlign(k,256) < 阈值）-> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckStreamK_Fp16_SmallK_False)
{
    CoreNumGuard coreGuard(0);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {4, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {4, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckStreamKNonContiguousShapeSupport(self, mat2, kCubeMathKeepDtype));
}

// FP16 大 K 通过阈值检查，但 bmn 切分数不满足 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckStreamK_Fp16_False)
{
    CoreNumGuard coreGuard(0);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {4, 16, 8192}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {4, 8192, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckStreamKNonContiguousShapeSupport(self, mat2, kCubeMathKeepDtype));
}

// FP32 未开 HF32 时基本块对齐值改用 32 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckStreamK_Fp32Keep_Align32_False)
{
    CoreNumGuard coreGuard(0);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {4, 16, 8192}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {4, 8192, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckStreamKNonContiguousShapeSupport(self, mat2, kCubeMathKeepDtype));
}

// aiv==2*aic 且 K 满足阈值、bmn 切分数满足 -> true
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckStreamK_Fp16_True)
{
    CoreNumGuard coreGuard(4);
    VectorCoreNumGuard vecGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {2, 16, 4096}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {2, 4096, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_TRUE(bmmu::CheckStreamKNonContiguousShapeSupport(self, mat2, kCubeMathKeepDtype));
}

// CheckNonContiguousTranspose
// 非连续视图约定：mat2 视图恒为 bkn；[1,0,2] 模式 strides={n, b*n, 1}（不需换轴），
// [2,0,1] 模式 strides={k, 1, b*k}（需要换内两轴）。IsTransposeNonContiguous 仅在 3510 arch 生效。

// 命中 mergebatch 模板 -> CONTINUOUS
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckNonContigTranspose_MergeHit_Continuous)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(2);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    // self 连续 {b=128,m=16,k=64}; mat2 视图 bkn {128,64,16} [2,0,1]
    auto* self = MakeTensor(executor, {128, 16, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {16, 128, 64}, {128, 64, 16},
                                op::Strides({64, 1, 8192}));
    auto* out = MakeTensor(executor, {128, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    bool swapA = false;
    bool swapB = false;
    // adj 语义与真实调用点一致：IsTransposeLastTwoDims(连续张量)=false
    auto mode = bmmu::CheckNonContiguousTranspose(self, mat2, swapA, swapB, nullptr, out, false, false,
                                                  kCubeMathKeepDtype);
    EXPECT_EQ(mode, bmmunn::NonContiguousMode::CONTINUOUS);
}

// B 非连续转置且命中 streamk -> CONTINUOUS
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckNonContigTranspose_StreamKHit_Continuous)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(4);
    VectorCoreNumGuard vecGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    // self 连续 {b=2,m=16,k=4096}; mat2 视图 bkn {2,4096,16} [2,0,1]
    auto* self = MakeTensor(executor, {2, 16, 4096}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {16, 2, 4096}, {2, 4096, 16},
                                op::Strides({4096, 1, 8192}));
    auto* out = MakeTensor(executor, {2, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    bool swapA = false;
    bool swapB = false;
    auto mode = bmmu::CheckNonContiguousTranspose(self, mat2, swapA, swapB, nullptr, out, false, false,
                                                  kCubeMathKeepDtype);
    EXPECT_EQ(mode, bmmunn::NonContiguousMode::CONTINUOUS);
    EXPECT_TRUE(swapB);
}

// A 连续但 iterbatch 校验不过（batch <= aicore）-> CONTINUOUS
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckNonContigTranspose_AContig_IterBatchMiss_Continuous)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    // self 连续 {4,16,64}; mat2 视图 bkn {4,64,16} [1,0,2]: strides={n, b*n, 1}={16,64,1}
    auto* self = MakeTensor(executor, {4, 16, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {64, 4, 16}, {4, 64, 16}, op::Strides({16, 64, 1}));
    auto* out = MakeTensor(executor, {4, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    bool swapA = false;
    bool swapB = false;
    auto mode = bmmu::CheckNonContiguousTranspose(self, mat2, swapA, swapB, nullptr, out, true, false,
                                                  kCubeMathKeepDtype);
    EXPECT_EQ(mode, bmmunn::NonContiguousMode::CONTINUOUS);
}

// A 非连续转置且 iterbatch 校验通过 -> CONTINUOUS（仅支持多 batch 载入模板）
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckNonContigTranspose_ATranspose_IterBatchHit_Continuous)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    // self 视图 {b=128,m=64,k=16} [1,0,2]: strides={k, b*k, 1}={16,2048,1}, storage {m,b,k}
    auto* self = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {64, 128, 16}, {128, 64, 16},
                                op::Strides({16, 2048, 1}));
    // mat2 视图 bkn {128,16,16} [2,0,1]: strides={k, 1, b*k}={16,1,2048}, storage {n,b,k}
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {16, 128, 16}, {128, 16, 16},
                                op::Strides({16, 1, 2048}));
    auto* out = MakeTensor(executor, {128, 64, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    bool swapA = false;
    bool swapB = false;
    auto mode = bmmu::CheckNonContiguousTranspose(self, mat2, swapA, swapB, nullptr, out, false, false,
                                                  kCubeMathKeepDtype);
    EXPECT_EQ(mode, bmmunn::NonContiguousMode::CONTINUOUS);
}

// A 非连续转置且 iterbatch 不过 -> AB_NON_CONTINUOUS
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckNonContigTranspose_ATranspose_ABNonContinuous)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {64, 4, 16}, {4, 64, 16}, op::Strides({16, 64, 1}));
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {16, 4, 16}, {4, 16, 16}, op::Strides({16, 1, 64}));
    auto* out = MakeTensor(executor, {4, 64, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    bool swapA = false;
    bool swapB = false;
    auto mode = bmmu::CheckNonContiguousTranspose(self, mat2, swapA, swapB, nullptr, out, false, false,
                                                  kCubeMathKeepDtype);
    EXPECT_EQ(mode, bmmunn::NonContiguousMode::AB_NON_CONTINUOUS);
    EXPECT_FALSE(swapA);
    EXPECT_TRUE(swapB);
}

// 仅 B 非连续转置且 iterbatch 通过 -> B_NON_CONTINUOUS
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckNonContigTranspose_BNonContinuous)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    // self 连续 {128,64,16}（m>n 使 mergebatch 不命中）; mat2 视图 bkn {128,16,16} [1,0,2]
    auto* self = MakeTensor(executor, {128, 64, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {16, 128, 16}, {128, 16, 16},
                                op::Strides({16, 2048, 1}));
    auto* out = MakeTensor(executor, {128, 64, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    bool swapA = false;
    bool swapB = false;
    auto mode = bmmu::CheckNonContiguousTranspose(self, mat2, swapA, swapB, nullptr, out, true, false,
                                                  kCubeMathKeepDtype);
    EXPECT_EQ(mode, bmmunn::NonContiguousMode::B_NON_CONTINUOUS);
    EXPECT_FALSE(swapB);
}

// A/B 均非连续转置且 A 不需换轴、B 也不需换轴 -> CONTINUOUS 拦截
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckNonContigTranspose_BothTransposedNoSwap_Continuous)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    // self [1,0,2] {4,16,64}: strides={k, b*k, 1}={64,256,1}; mat2 [1,0,2] {4,64,16}: strides={16,64,1}
    auto* self = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {16, 4, 64}, {4, 16, 64},
                                op::Strides({64, 256, 1}));
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {64, 4, 16}, {4, 64, 16}, op::Strides({16, 64, 1}));
    auto* out = MakeTensor(executor, {4, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    bool swapA = false;
    bool swapB = false;
    auto mode = bmmu::CheckNonContiguousTranspose(self, mat2, swapA, swapB, nullptr, out, false, false,
                                                  kCubeMathKeepDtype);
    EXPECT_EQ(mode, bmmunn::NonContiguousMode::CONTINUOUS);
}

// 转置场景下左右 dtype 不一致 -> CONTINUOUS
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckNonContigTranspose_DtypeMismatch_Continuous)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {128, 16, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT, {16, 128, 64}, {128, 64, 16},
                                op::Strides({64, 1, 8192}));
    auto* out = MakeTensor(executor, {128, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    bool swapA = false;
    bool swapB = false;
    auto mode = bmmu::CheckNonContiguousTranspose(self, mat2, swapA, swapB, nullptr, out, true, false,
                                                  kCubeMathKeepDtype);
    EXPECT_EQ(mode, bmmunn::NonContiguousMode::CONTINUOUS);
}

TEST_F(BatchMatmulL0OpDirectTest, Util_ExecBmmV2_NonContiguous_OutputDtype)
{
    CoreNumGuard coreGuard(8);
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    for (const auto dtype : {op::DataType::DT_FLOAT16, op::DataType::DT_BF16}) {
        for (const auto outputDtype : {dtype, op::DataType::DT_FLOAT}) {
            auto uniqueExecutor = CREATE_EXECUTOR();
            ASSERT_NE(uniqueExecutor.get(), nullptr);
            auto* executor = uniqueExecutor.get();
            auto* self = MakeViewTensor(executor, dtype, {64, 4, 16}, {4, 64, 16}, op::Strides({16, 64, 1}));
            auto* mat2 = MakeViewTensor(executor, dtype, {16, 4, 16}, {4, 16, 16}, op::Strides({16, 1, 64}));
            ASSERT_NE(self, nullptr);
            ASSERT_NE(mat2, nullptr);
            auto* out = MakeTensor(executor, {4, 64, 16}, outputDtype, op::Format::FORMAT_ND);
            ASSERT_NE(out, nullptr);
            bool swapA = false;
            bool swapB = false;
            const auto mode = bmmu::CheckNonContiguousTranspose(self, mat2, swapA, swapB, nullptr, out, false, false,
                                                                kCubeMathKeepDtype);
            EXPECT_EQ(mode, outputDtype == dtype ? bmmunn::NonContiguousMode::AB_NON_CONTINUOUS :
                                                   bmmunn::NonContiguousMode::CONTINUOUS);
            const auto* result = bmmunn::ExecBmmOpWithBiasV2(self, mat2, nullptr, out, kCubeMathKeepDtype, executor);
            ASSERT_NE(result, nullptr);
            EXPECT_EQ(result->GetDataType(), outputDtype);
            EXPECT_EQ(result->GetViewShape(), out->GetViewShape());
        }
    }
}

// CheckSocIfBatchMatMulToMulDefault / 路由

// 默认 SoC 检查函数直调恒 false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckSocIfBatchMatMulToMulDefault_False)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* self = MakeTensor(uniqueExecutor.get(), {2, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(uniqueExecutor.get(), {2, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckSocIfBatchMatMulToMulDefault(self, mat2, false, false));
}

// arch 不在函数映射表（DAV_1001）时路由到 CheckSocIfBatchMatMulToMulDefault
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckArchIfBatchMatMulToMul_UnmappedArch_RoutesDefault)
{
    NpuArchManager archManager(NpuArch::DAV_1001);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* self = MakeTensor(uniqueExecutor.get(), {2, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(uniqueExecutor.get(), {2, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckArchIfBatchMatMulToMul(self, mat2, false, false));
}

// checkFusedmm

// 空 tensor 拦截 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckFusedmm_EmptyTensor_False)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* self = MakeTensor(executor, {2, 0, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {2, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* alpha = executor->AllocScalar(1.0f);
    auto* beta = executor->AllocScalar(1.0f);
    ASSERT_NE(alpha, nullptr);
    ASSERT_NE(beta, nullptr);
    bool swapB = false;
    EXPECT_FALSE(bmmunn::checkFusedmm(bias, self, mat2, alpha, beta, kCubeMathUseHf32, swapB));
}

// self/mat2 非三维 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckFusedmm_Non3Dim_False)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* self = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* alpha = executor->AllocScalar(1.0f);
    auto* beta = executor->AllocScalar(1.0f);
    bool swapB = false;
    EXPECT_FALSE(bmmunn::checkFusedmm(bias, self, mat2, alpha, beta, kCubeMathUseHf32, swapB));
}

// bias 维度非 2/3 维 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckFusedmm_BiasDimUnsupported_False)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* self = MakeTensor(executor, {2, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {2, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* alpha = executor->AllocScalar(1.0f);
    auto* beta = executor->AllocScalar(1.0f);
    bool swapB = false;
    EXPECT_FALSE(bmmunn::checkFusedmm(bias, self, mat2, alpha, beta, kCubeMathUseHf32, swapB));
}

// NZ 格式拦截 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckFusedmm_NzFormat_False)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* self = MakeTensor(executor, {2, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {2, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_FRACTAL_NZ);
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* alpha = executor->AllocScalar(1.0f);
    auto* beta = executor->AllocScalar(1.0f);
    bool swapB = false;
    EXPECT_FALSE(bmmunn::checkFusedmm(bias, self, mat2, alpha, beta, kCubeMathUseHf32, swapB));
}

// mat2 非连续转置校验不过（连续张量）-> false（需 3510 arch 与 iterbatch 通过）
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckFusedmm_Mat2Contiguous_False)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* self = MakeTensor(executor, {128, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {128, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* alpha = executor->AllocScalar(1.0f);
    auto* beta = executor->AllocScalar(1.0f);
    bool swapB = false;
    EXPECT_FALSE(bmmunn::checkFusedmm(bias, self, mat2, alpha, beta, kCubeMathUseHf32, swapB));
}

// 二维 bias 形状与 aM/bN 不匹配 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckFusedmm_2dBiasShapeMismatch_False)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {8, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* self = MakeTensor(executor, {128, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    // mat2 视图 bkn {128,16,16} [2,0,1]: strides={k, 1, b*k}={16,1,2048}
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT, {16, 128, 16}, {128, 16, 16},
                                op::Strides({16, 1, 2048}));
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* alpha = executor->AllocScalar(1.0f);
    auto* beta = executor->AllocScalar(1.0f);
    bool swapB = false;
    EXPECT_FALSE(bmmunn::checkFusedmm(bias, self, mat2, alpha, beta, kCubeMathUseHf32, swapB));
}

// 三维 bias 形状与 aM/bN 不匹配 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckFusedmm_3dBiasShapeMismatch_False)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {1, 8, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* self = MakeTensor(executor, {128, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT, {16, 128, 16}, {128, 16, 16},
                                op::Strides({16, 1, 2048}));
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* alpha = executor->AllocScalar(1.0f);
    auto* beta = executor->AllocScalar(1.0f);
    bool swapB = false;
    EXPECT_FALSE(bmmunn::checkFusedmm(bias, self, mat2, alpha, beta, kCubeMathUseHf32, swapB));
}

// 三维 bias 形状完全匹配 -> true
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckFusedmm_3dBiasShapeMatch_True)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {128, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* self = MakeTensor(executor, {128, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT, {16, 128, 16}, {128, 16, 16},
                                op::Strides({16, 1, 2048}));
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* alpha = executor->AllocScalar(1.0f);
    auto* beta = executor->AllocScalar(1.0f);
    bool swapB = false;
    EXPECT_TRUE(bmmunn::checkFusedmm(bias, self, mat2, alpha, beta, kCubeMathUseHf32, swapB));
    EXPECT_TRUE(swapB);
}

// ExecFusedmmOp

// 换轴分支 + 转置 self 分支 + bias 处理：全链路直调 -> 非空输出
TEST_F(BatchMatmulL0OpDirectTest, Util_ExecFusedmmOp_SwapAndBias)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* self = MakeTensor(executor, {128, 16, 32}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    // mat2 视图 bkn {128,32,16} [2,0,1]: strides={32,1,4096}, storage {n,b,k}={16,128,32}
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT, {16, 128, 32}, {128, 32, 16},
                                op::Strides({32, 1, 4096}));
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* out = bmmunn::ExecFusedmmOp(bias, self, mat2, kCubeMathUseHf32, true, executor);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetViewShape(), op::Shape({128, 16, 16}));
}

// 不换轴分支 + Contiguous 分支（self 为 [1,0,2] 非连续视图，
// IsTransposeLastTwoDims=false）：全链路直调 -> 非空输出
TEST_F(BatchMatmulL0OpDirectTest, Util_ExecFusedmmOp_NoSwapViewSelf)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    // self 视图 {b,m,k}={128,16,32} [1,0,2]: strides={k, b*k, 1}={32,4096,1}, storage {m,b,k}={16,128,32}
    auto* self = MakeViewTensor(executor, op::DataType::DT_FLOAT, {16, 128, 32}, {128, 16, 32},
                                op::Strides({32, 4096, 1}));
    auto* mat2 = MakeTensor(executor, {128, 32, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* out = bmmunn::ExecFusedmmOp(bias, self, mat2, kCubeMathUseHf32, false, executor);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetViewShape(), op::Shape({128, 16, 16}));
}

// batch 数不足 128 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckShapeEqualToMul_BatchTooSmall_False)
{
    EXPECT_FALSE(bmmu::CheckShapeEqualToMul(64, 64, 64, 2, 16));
}

// nDim 落在 (32/dataSize, 256/dataSize] 区间 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckShapeEqualToMul_NInRange_False)
{
    EXPECT_FALSE(bmmu::CheckShapeEqualToMul(64, 64, 128, 2, 16));
}

// nDim == 1 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckShapeEqualToMul_NDimOne_False)
{
    EXPECT_FALSE(bmmu::CheckShapeEqualToMul(64, 1, 128, 2, 16));
}

// CheckArchIfBatchMatMulToMulDav3510 直调（batch 数小于 aicore 数 -> 不命中 iterbatch，
// CheckShapeEqualToMul 亦不满足 -> 返回 true 表示可转 Mul）
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckArchIfBMMToMulDav3510_Direct)
{
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {4, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    // batchNum=4 < aicoreNum=8 -> fitIterBatch=false；batchNum=4 < 128 -> fitBatchMatMulToMul=false
    EXPECT_TRUE(bmmu::CheckArchIfBatchMatMulToMulDav3510(self, mat2, false, false));
}

// BF16 输入命中条件第二个子表达式，ND->ND 走 BatchMatMulNd（439）
TEST_F(BatchMatmulL0OpDirectTest, Util_GetBatchMatmulOp_Bf16NdToBf16Nd_ArchNot2201)
{
    NpuArchManager archManager(NpuArch::DAV_1001);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* x1 = MakeTensor(executor, {2, 64, 128}, op::DataType::DT_BF16, op::Format::FORMAT_ND);
    auto* x2 = MakeTensor(executor, {2, 128, 64}, op::DataType::DT_BF16, op::Format::FORMAT_ND);
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    MmOpInfo info{};
    info.ori_info.self_dtype = op::DataType::DT_BF16;
    info.ori_info.self_format = op::Format::FORMAT_ND;
    info.ori_info.mat2_dtype = op::DataType::DT_BF16;
    info.ori_info.mat2_format = op::Format::FORMAT_ND;
    info.ori_info.output_dtype = op::DataType::DT_BF16;
    info.ori_info.output_format = op::Format::FORMAT_ND;
    info.support_info = info.ori_info;
    info.opImplModeEnum = 0x1;
    auto* out = bmmu::GetBatchMatmulOp(x1, x2, nullptr, info, false, false, false, executor, false);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDataType(), op::DataType::DT_BF16);
    EXPECT_EQ(out->GetViewShape(), op::Shape({2, 64, 64}));
}

// aicoreNum 为 0（桩默认值）-> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckTransNonContig_ZeroAicore_False)
{
    CoreNumGuard coreGuard(0);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {128, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {128, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckTransNonContiguousShapeSupport(self, mat2, nullptr));
}

// FP32 输入且未开 HF32（KEEP_DTYPE）-> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckMergeBatch_Fp32KeepDtype_False)
{
    CoreNumGuard coreGuard(2);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {128, 16, 64}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {128, 64, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckMergeBatchNonContiguousShapeSupport(self, mat2, nullptr, false, false, kCubeMathKeepDtype));
}

// 左右矩阵 batch 维不相等 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckStreamK_BatchNotEqual_False)
{
    CoreNumGuard coreGuard(0);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {2, 16, 8192}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {4, 8192, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    EXPECT_FALSE(bmmu::CheckStreamKNonContiguousShapeSupport(self, mat2, kCubeMathKeepDtype));
}

// mat2 非转置（连续张量）-> CONTINUOUS
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckNonContigTranspose_BNotTransposed_Continuous)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {4, 16, 64}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {4, 64, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* out = MakeTensor(executor, {4, 16, 16}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    bool swapA = false;
    bool swapB = false;
    auto mode = bmmu::CheckNonContiguousTranspose(self, mat2, swapA, swapB, nullptr, out, false, false,
                                                  kCubeMathKeepDtype);
    EXPECT_EQ(mode, bmmunn::NonContiguousMode::CONTINUOUS);
}

// bias 空指针拦截 -> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckFusedmm_NullBias_False)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* self = MakeTensor(executor, {2, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeTensor(executor, {2, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* alpha = executor->AllocScalar(1.0f);
    auto* beta = executor->AllocScalar(1.0f);
    bool swapB = false;
    EXPECT_FALSE(bmmunn::checkFusedmm(nullptr, self, mat2, alpha, beta, kCubeMathUseHf32, swapB));
}

// iterbatch 校验不过（batch < aicore）-> false
TEST_F(BatchMatmulL0OpDirectTest, Util_CheckFusedmm_IterBatchMiss_False)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* self = MakeTensor(executor, {4, 16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT, {16, 4, 16}, {4, 16, 16}, op::Strides({16, 1, 64}));
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* alpha = executor->AllocScalar(1.0f);
    auto* beta = executor->AllocScalar(1.0f);
    bool swapB = false;
    EXPECT_FALSE(bmmunn::checkFusedmm(bias, self, mat2, alpha, beta, kCubeMathUseHf32, swapB));
}

// self 为转置视图（IsTransposeLastTwoDims=true）时 CreateView 换轴分支 -> 非空输出
TEST_F(BatchMatmulL0OpDirectTest, Util_ExecFusedmmOp_TransposedSelf)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    auto* bias = MakeTensor(executor, {16, 16}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    // self 视图 {b,m,k}={128,16,32} 为 {b,k,m} 连续 storage 的转置视图: strides={mk, 1, m}={512,1,16}
    auto* self = MakeViewTensor(executor, op::DataType::DT_FLOAT, {128, 32, 16}, {128, 16, 32},
                                op::Strides({512, 1, 16}));
    // mat2 视图 bkn {128,32,16} [2,0,1]: strides={32,1,4096}, storage {16,128,32}
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT, {16, 128, 32}, {128, 32, 16},
                                op::Strides({32, 1, 4096}));
    ASSERT_NE(bias, nullptr);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    auto* out = bmmunn::ExecFusedmmOp(bias, self, mat2, kCubeMathUseHf32, true, executor);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetViewShape(), op::Shape({128, 16, 16}));
}

// 公开入口（aclnnBaddbmm -> checkFusedmm/ExecFusedmmOp，so 侧同源实现）

// checkFusedmm 全通过 -> ExecFusedmmOp 全链路（3510 arch + iterbatch 满足 + mat2 非连续转置视图）
TEST_F(BatchMatmulL0OpDirectTest, baddbmm_fusedmm_3510_end2end)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto self = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto batch1 = TensorDesc({128, 16, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    // mat2 视图 bkn {128,32,16} [2,0,1]: strides={32,1,4096}, storage {16,128,32}
    auto batch2 = TensorDesc({128, 32, 16}, ACL_FLOAT, ACL_FORMAT_ND, {32, 1, 4096}, 0, {16, 128, 32})
                      .ValueRange(-2, 2);
    auto out = TensorDesc({128, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto beta = ScalarDesc(1.0f);
    auto alpha = ScalarDesc(1.0f);
    int8_t cubeMathType = kCubeMathUseHf32;
    auto ut = OP_API_UT(aclnnBaddbmm, INPUT(self, batch1, batch2, beta, alpha), OUTPUT(out), cubeMathType);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// checkFusedmm 在 mat2 连续时返回 false，回落常规 baddbmm 链路
TEST_F(BatchMatmulL0OpDirectTest, baddbmm_fusedmm_Mat2Contiguous_Fallback)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    CoreNumGuard coreGuard(8);
    auto self = TensorDesc({16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto batch1 = TensorDesc({128, 16, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto batch2 = TensorDesc({128, 32, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out = TensorDesc({128, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto beta = ScalarDesc(1.0f);
    auto alpha = ScalarDesc(1.0f);
    int8_t cubeMathType = kCubeMathUseHf32;
    auto ut = OP_API_UT(aclnnBaddbmm, INPUT(self, batch1, batch2, beta, alpha), OUTPUT(out), cubeMathType);
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// Cube math type promotion

// CalcPromoteTypeCubemathtype 不支持的 dtype（INT8/STRING）且 cubeMathType != USE_FP16 -> OP_LOGE +
// DT_UNDEFINED
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcPromoteTypeCubemathtype_UnsupportedDtype_Undefined)
{
    EXPECT_EQ(Ops::NN::CalcPromoteTypeCubemathtype(op::DataType::DT_INT8, op::KEEP_DTYPE), op::DataType::DT_UNDEFINED);
    EXPECT_EQ(Ops::NN::CalcPromoteTypeCubemathtype(op::DataType::DT_STRING, op::ALLOW_FP32_DOWN_PRECISION),
              op::DataType::DT_UNDEFINED);
}

// CalcUseFp16PromoteType FP16 / FP32 -> 统一降为 FP16
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcUseFp16PromoteType_Fp16AndFp32_ToFp16)
{
    EXPECT_EQ(Ops::NN::CalcUseFp16PromoteType(op::DataType::DT_FLOAT16), op::DataType::DT_FLOAT16);
    EXPECT_EQ(Ops::NN::CalcUseFp16PromoteType(op::DataType::DT_FLOAT), op::DataType::DT_FLOAT16);
}

// CalcUseFp16PromoteType BF16 -> OP_LOGW 警告 + 返回 FP16
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcUseFp16PromoteType_Bf16WarnToFp16)
{
    EXPECT_EQ(Ops::NN::CalcUseFp16PromoteType(op::DataType::DT_BF16), op::DataType::DT_FLOAT16);
}

// CalcUseFp16PromoteType HIF8 / FP8_E4M3FN -> OP_LOGW 警告 + 返回原 dtype（不降级）
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcUseFp16PromoteType_Hif8Fp8WarnKeepSelf)
{
    EXPECT_EQ(Ops::NN::CalcUseFp16PromoteType(op::DataType::DT_HIFLOAT8), op::DataType::DT_HIFLOAT8);
    EXPECT_EQ(Ops::NN::CalcUseFp16PromoteType(op::DataType::DT_FLOAT8_E4M3FN), op::DataType::DT_FLOAT8_E4M3FN);
}

// CalcUseFp16PromoteType 不支持的 dtype（INT8）-> OP_LOGE + DT_UNDEFINED
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcUseFp16PromoteType_UnsupportedDtype_Undefined)
{
    EXPECT_EQ(Ops::NN::CalcUseFp16PromoteType(op::DataType::DT_INT8), op::DataType::DT_UNDEFINED);
}

// CalcUseHf32PromoteType FP16/BF16/HIF8/FP8_E4M3FN -> OP_LOGW 警告 + 返回原 dtype
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcUseHf32PromoteType_NonFloatWarnKeepSelf)
{
    EXPECT_EQ(Ops::NN::CalcUseHf32PromoteType(op::DataType::DT_FLOAT16), op::DataType::DT_FLOAT16);
    EXPECT_EQ(Ops::NN::CalcUseHf32PromoteType(op::DataType::DT_BF16), op::DataType::DT_BF16);
    EXPECT_EQ(Ops::NN::CalcUseHf32PromoteType(op::DataType::DT_HIFLOAT8), op::DataType::DT_HIFLOAT8);
    EXPECT_EQ(Ops::NN::CalcUseHf32PromoteType(op::DataType::DT_FLOAT8_E4M3FN), op::DataType::DT_FLOAT8_E4M3FN);
}

// CalcUseHf32PromoteType FP32 -> 保持 FP32
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcUseHf32PromoteType_FloatPassthrough)
{
    EXPECT_EQ(Ops::NN::CalcUseHf32PromoteType(op::DataType::DT_FLOAT), op::DataType::DT_FLOAT);
}

// CalcUseHf32PromoteType 不支持的 dtype（INT8）-> OP_LOGE + DT_UNDEFINED
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcUseHf32PromoteType_UnsupportedDtype_Undefined)
{
    EXPECT_EQ(Ops::NN::CalcUseHf32PromoteType(op::DataType::DT_INT8), op::DataType::DT_UNDEFINED);
}

// CalcAllowFp32DownPrecisionPromoteType FP16 / BF16 -> 返回原 dtype
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcAllowFp32DownPrecisionPromoteType_Fp16Bf16Passthrough)
{
    EXPECT_EQ(Ops::NN::CalcAllowFp32DownPrecisionPromoteType(op::DataType::DT_FLOAT16), op::DataType::DT_FLOAT16);
    EXPECT_EQ(Ops::NN::CalcAllowFp32DownPrecisionPromoteType(op::DataType::DT_BF16), op::DataType::DT_BF16);
}

// CalcAllowFp32DownPrecisionPromoteType FP32 且 IsCubeSupportHf32()=true（DAV_2201）-> 保持 FP32
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcAllowFp32DownPrecisionPromoteType_Float_Hf32Supported_KeepFp32)
{
    NpuArchManager archManager(NpuArch::DAV_2201);
    EXPECT_EQ(Ops::NN::CalcAllowFp32DownPrecisionPromoteType(op::DataType::DT_FLOAT), op::DataType::DT_FLOAT);
}

// CalcAllowFp32DownPrecisionPromoteType FP32 且 IsCubeSupportHf32()=false（DAV_1001）-> OP_LOGD + 降为 FP16
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcAllowFp32DownPrecisionPromoteType_Float_Hf32NotSupported_DownToFp16)
{
    NpuArchManager archManager(NpuArch::DAV_1001);
    EXPECT_EQ(Ops::NN::CalcAllowFp32DownPrecisionPromoteType(op::DataType::DT_FLOAT), op::DataType::DT_FLOAT16);
}

// CalcAllowFp32DownPrecisionPromoteType HIF8 / FP8_E4M3FN -> OP_LOGW 警告 + 返回原 dtype
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcAllowFp32DownPrecisionPromoteType_Hif8Fp8WarnKeepSelf)
{
    EXPECT_EQ(Ops::NN::CalcAllowFp32DownPrecisionPromoteType(op::DataType::DT_HIFLOAT8), op::DataType::DT_HIFLOAT8);
    EXPECT_EQ(Ops::NN::CalcAllowFp32DownPrecisionPromoteType(op::DataType::DT_FLOAT8_E4M3FN),
              op::DataType::DT_FLOAT8_E4M3FN);
}

// CalcAllowFp32DownPrecisionPromoteType 不支持的 dtype（INT8）-> OP_LOGE + DT_UNDEFINED
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcAllowFp32DownPrecisionPromoteType_UnsupportedDtype_Undefined)
{
    EXPECT_EQ(Ops::NN::CalcAllowFp32DownPrecisionPromoteType(op::DataType::DT_INT8), op::DataType::DT_UNDEFINED);
}

// CalcKeepDtypePromoteType FP16/BF16/FP32/HIF8/FP8_E4M3FN 五种支持 dtype -> 均返回原 dtype
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcKeepDtypePromoteType_SupportedDtypesPassthrough)
{
    EXPECT_EQ(Ops::NN::CalcKeepDtypePromoteType(op::DataType::DT_FLOAT16), op::DataType::DT_FLOAT16);
    EXPECT_EQ(Ops::NN::CalcKeepDtypePromoteType(op::DataType::DT_BF16), op::DataType::DT_BF16);
    EXPECT_EQ(Ops::NN::CalcKeepDtypePromoteType(op::DataType::DT_FLOAT), op::DataType::DT_FLOAT);
    EXPECT_EQ(Ops::NN::CalcKeepDtypePromoteType(op::DataType::DT_HIFLOAT8), op::DataType::DT_HIFLOAT8);
    EXPECT_EQ(Ops::NN::CalcKeepDtypePromoteType(op::DataType::DT_FLOAT8_E4M3FN), op::DataType::DT_FLOAT8_E4M3FN);
}

// CalcKeepDtypePromoteType 不支持的 dtype（INT8）-> OP_LOGE 后仍返回原 dtype（注意非 UNDEFINED）
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcKeepDtypePromoteType_UnsupportedDtype_ReturnSelf)
{
    EXPECT_EQ(Ops::NN::CalcKeepDtypePromoteType(op::DataType::DT_INT8), op::DataType::DT_INT8);
}

// CalcForceGrpAccForFp32PromoteType FP32 -> 返回原 dtype
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcForceGrpAccForFp32PromoteType_FloatPassthrough)
{
    EXPECT_EQ(Ops::NN::CalcForceGrpAccForFp32PromoteType(op::DataType::DT_FLOAT), op::DataType::DT_FLOAT);
}

// CalcForceGrpAccForFp32PromoteType 非 FP32（FP16）-> OP_LOGE 后仍返回原 dtype
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcForceGrpAccForFp32PromoteType_UnsupportedDtype_ReturnSelf)
{
    EXPECT_EQ(Ops::NN::CalcForceGrpAccForFp32PromoteType(op::DataType::DT_FLOAT16), op::DataType::DT_FLOAT16);
}

// CalcPromoteTypeCubeMathTypeNew 6 个 cubeMathType 路由 + 未匹配分支
//   每个路由用与下游函数行为可区分的 dtype 断言，同时证明路由正确性与下游分支行为：
//   USE_FP16(2)+BF16 -> FP16（CalcUseFp16PromoteType 的 BF16 警告分支）；
//   USE_HF32(3)+FP16 -> FP16（CalcUseHf32PromoteType 的警告保原分支）；
//   ALLOW_FP32_DOWN_PRECISION(1)+FP32（DAV_2201，IsCubeSupportHf32=true）-> FP32；
//   KEEP_DTYPE(0)+HIF8 -> HIF8（CalcKeepDtypePromoteType 直通分支）；
//   USE_FP32_ADD(4)+FP16 -> FP16（CalcForceGrpAccForFp32PromoteType 的 default 报错保原分支）；
//   未匹配 0x7F+FP32 -> OP_LOGW + 返回原 dtype。
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcPromoteTypeCubeMathTypeNew_MathTypeRoutes)
{
    NpuArchManager archManager(NpuArch::DAV_2201);
    EXPECT_EQ(Ops::NN::CalcPromoteTypeCubeMathTypeNew(op::DataType::DT_BF16, op::USE_FP16), op::DataType::DT_FLOAT16);
    EXPECT_EQ(Ops::NN::CalcPromoteTypeCubeMathTypeNew(op::DataType::DT_FLOAT16, op::USE_HF32),
              op::DataType::DT_FLOAT16);
    EXPECT_EQ(Ops::NN::CalcPromoteTypeCubeMathTypeNew(op::DataType::DT_FLOAT, op::ALLOW_FP32_DOWN_PRECISION),
              op::DataType::DT_FLOAT);
    EXPECT_EQ(Ops::NN::CalcPromoteTypeCubeMathTypeNew(op::DataType::DT_HIFLOAT8, op::KEEP_DTYPE),
              op::DataType::DT_HIFLOAT8);
    EXPECT_EQ(Ops::NN::CalcPromoteTypeCubeMathTypeNew(op::DataType::DT_FLOAT16, op::USE_FP32_ADD),
              op::DataType::DT_FLOAT16);
    EXPECT_EQ(Ops::NN::CalcPromoteTypeCubeMathTypeNew(op::DataType::DT_FLOAT, static_cast<int8_t>(0x7F)),
              op::DataType::DT_FLOAT);
}

// CalcPromoteTypeCubeMathTypeNew ALLOW_FP32_DOWN_PRECISION 路由 + IsCubeSupportHf32()=false（DAV_1001）
//   组合态：路由至 CalcAllowFp32DownPrecisionPromoteType 的 FP32 降级分支 -> FP16
TEST_F(BatchMatmulL0OpDirectTest, Util_CalcPromoteTypeCubeMathTypeNew_AllowDown_Hf32NotSupported_DownToFp16)
{
    NpuArchManager archManager(NpuArch::DAV_1001);
    EXPECT_EQ(Ops::NN::CalcPromoteTypeCubeMathTypeNew(op::DataType::DT_FLOAT, op::ALLOW_FP32_DOWN_PRECISION),
              op::DataType::DT_FLOAT16);
}

// NeedCubeGoHF32 IsCubeSupportHf32 两态 + BF16/FP16 警告分支
//   true 态（DAV_2201）：FP32+USE_HF32 -> true；FP32+ALLOW_FP32_DOWN_PRECISION -> true；
//     非 FP32（BF16/FP16，各触发 OP_LOGW）或非 HF32 类 cubeMathType（KEEP_DTYPE）-> false。
//   false 态（DAV_1001）：FP32+USE_HF32 / FP32+ALLOW_FP32_DOWN_PRECISION -> false。
TEST_F(BatchMatmulL0OpDirectTest, Util_NeedCubeGoHF32_TwoStates)
{
    {
        NpuArchManager archManager(NpuArch::DAV_2201);
        EXPECT_TRUE(Ops::NN::NeedCubeGoHF32(op::DataType::DT_FLOAT, op::USE_HF32));
        EXPECT_TRUE(Ops::NN::NeedCubeGoHF32(op::DataType::DT_FLOAT, op::ALLOW_FP32_DOWN_PRECISION));
        EXPECT_FALSE(Ops::NN::NeedCubeGoHF32(op::DataType::DT_BF16, op::USE_HF32));
        EXPECT_FALSE(Ops::NN::NeedCubeGoHF32(op::DataType::DT_FLOAT16, op::USE_HF32));
        EXPECT_FALSE(Ops::NN::NeedCubeGoHF32(op::DataType::DT_FLOAT, op::KEEP_DTYPE));
    }
    {
        NpuArchManager archManager(NpuArch::DAV_1001);
        EXPECT_FALSE(Ops::NN::NeedCubeGoHF32(op::DataType::DT_FLOAT, op::USE_HF32));
        EXPECT_FALSE(Ops::NN::NeedCubeGoHF32(op::DataType::DT_FLOAT, op::ALLOW_FP32_DOWN_PRECISION));
    }
}

TEST_F(BatchMatmulL0OpDirectTest, Util_PrintIndex_Format)
{
    EXPECT_EQ(Ops::NN::PrintIndex(std::vector<int>{0, 2, 1}), "[0,2,1]");
    EXPECT_EQ(Ops::NN::PrintIndex(std::vector<int>{1}), "[1]");
    EXPECT_EQ(Ops::NN::PrintIndex(std::vector<int>{}), "[]");
}

TEST_F(BatchMatmulL0OpDirectTest, Util_CheckTransposeNonContigStride_UnsupportedIndex)
{
    op::Shape viewShape{2, 3, 4};
    op::Strides viewStrides{12, 1, 3};
    bool needSwap = false;
    EXPECT_FALSE(Ops::NN::CheckTransposeNonContiguousStridePattern(viewShape, viewStrides, needSwap));
    EXPECT_FALSE(needSwap);
}

TEST_F(BatchMatmulL0OpDirectTest, Util_ProcessEmptyTensor_EmptyOut)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeTensor(executor, {2, 0, 4}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    const aclTensor* mat2 = MakeTensor(executor, {2, 4, 8}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);

    const aclTensor* out = bmmu::CallProcessEmptyTensor(self, mat2, executor);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetViewShape().GetDimNum(), 3);
    EXPECT_EQ(out->GetViewShape().GetDim(0), 2);
    EXPECT_EQ(out->GetViewShape().GetDim(1), 0);
    EXPECT_EQ(out->GetViewShape().GetDim(2), 8);
    EXPECT_TRUE(out->IsEmpty());
}

TEST_F(BatchMatmulL0OpDirectTest, Util_ProcessEmptyTensor_NonEmptyOut)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeTensor(executor, {2, 3, 4}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    const aclTensor* mat2 = MakeTensor(executor, {2, 4, 8}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);

    EXPECT_EQ(bmmu::CallProcessEmptyTensor(self, mat2, executor), nullptr);
}

TEST_F(l2_batch_matmul_test, ascend950_bmm_fp16_basic)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1_desc = TensorDesc({2, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto x2_desc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_desc = TensorDesc({2, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(x1_desc, x2_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend950_bmm_fp32)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1_desc = TensorDesc({2, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto x2_desc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_desc = TensorDesc({2, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(x1_desc, x2_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend950_bmm_trans)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1_desc_t = TensorDesc({16, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND, {512, 1, 16}, 0, {16, 32, 16})
                         .ValueRange(-2, 2);
    auto x2_desc_t = TensorDesc({16, 32, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {2048, 1, 32}, 0, {16, 64, 32})
                         .ValueRange(-2, 2);
    auto out_desc = TensorDesc({16, 16, 64}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(x1_desc_t, x2_desc_t), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend950_bmm_nz)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1_desc = TensorDesc({2, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto x2_desc = TensorDesc({2, 3, 4}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ).ValueRange(-2, 2);
    auto out_desc = TensorDesc({2, 2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(x1_desc, x2_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend950_bmm_empty_tensor)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1_desc = TensorDesc({2, 0, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto x2_desc = TensorDesc({2, 4, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_desc = TensorDesc({2, 0, 8}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(x1_desc, x2_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_batch_matmul_test, ascend950_bmm_invalid_dtype)
{
    op::NpuArchManager archManager(Ops::Base::DAV_3510);
    auto x1_desc = TensorDesc({2, 2, 3}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto x2_desc = TensorDesc({2, 3, 4}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_desc = TensorDesc({2, 2, 4}, ACL_BOOL, ACL_FORMAT_ND).Precision(0.005, 0.005);
    int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
    auto ut = OP_API_UT(aclnnBatchMatMul, INPUT(x1_desc, x2_desc), OUTPUT(out_desc), cube_math_type);
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// CollapseExpandBroadcastBatch（expand 广播 batch stride=0）
namespace {
const aclTensor* MakeUtBroadcastBatchSelf(aclOpExecutor* executor, int64_t b, int64_t m, int64_t k)
{
    // self 视图 {b,m,k} stride {0,k,1}（batch 广播），storage 连续 {m,k}
    return MakeViewTensor(executor, op::DataType::DT_FLOAT16, {m, k}, {b, m, k}, op::Strides({0, k, 1}));
}

const aclTensor* MakeUtBroadcastBatchMat2(aclOpExecutor* executor, int64_t b, int64_t k, int64_t n)
{
    // mat2 视图 {b,k,n} stride {0,1,k}（batch 广播 + 末两维转置），storage 连续 {n,k}
    return MakeViewTensor(executor, op::DataType::DT_FLOAT16, {n, k}, {b, k, n}, op::Strides({0, 1, k}));
}
} // namespace

// 对侧提供完整 batch 且与 out 一致、且为纯 ND 连续视图 -> 折叠广播 side 为 1
TEST_F(BatchMatmulL0OpDirectTest, Util_CollapseExpandBroadcastBatch_CollapseWhenOtherProvidesBatch)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const int64_t b = 4;
    const int64_t m = 2;
    const int64_t k = 8;
    const int64_t n = 16;
    auto* self = MakeTensor(executor, {b, m, k}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    // mat2 视图 {b,k,n} stride {0,n,1}（expand 广播 + ND 连续），storage 连续 {k,n}
    auto* mat2 = MakeViewTensor(executor, op::DataType::DT_FLOAT16, {k, n}, {b, k, n}, op::Strides({0, n, 1}));
    auto* out = MakeTensor(executor, {b, m, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    auto* res = bmmu::CollapseExpandBroadcastBatch(mat2, self, out, executor);
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res->GetViewShape().GetDim(0), 1);
    EXPECT_EQ(res->GetViewShape().GetDim(1), k);
    EXPECT_EQ(res->GetViewShape().GetDim(2), n);
}

// 对侧提供完整 batch，输入为内两轴转置视图（expand 广播 + transpose）：仍折叠 batch 维，
// 真实 offset 及 format 字段写回描述符，切片基址保留，折叠视图与 batch=0 逻辑数据一致
TEST_F(BatchMatmulL0OpDirectTest, Util_CollapseExpandBroadcastBatch_FoldWhenTransposedView)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const int64_t b = 4;
    const int64_t m = 2;
    const int64_t k = 8;
    const int64_t n = 16;
    auto* self = MakeTensor(executor, {b, m, k}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* mat2 = MakeUtBroadcastBatchMat2(executor, b, k, n); // {b,k,n} stride {0,1,k}（转置）
    auto* out = MakeTensor(executor, {b, m, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    auto* res = bmmu::CollapseExpandBroadcastBatch(mat2, self, out, executor);
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res->GetViewShape().GetDim(0), 1);
    EXPECT_EQ(res->GetViewShape().GetDim(1), k);
    EXPECT_EQ(res->GetViewShape().GetDim(2), n);
    EXPECT_EQ(res->GetViewOffset(), mat2->GetViewOffset());
}

// sliceK + 内两轴转置 + 非零 view offset：折叠后保留完整 storage 与真实 offset（只应用一次）。
// 对应 {b,m,k} stride {0,1,kFull}、offset 非 0 的切片转置视图（曾触发 ViewShape overlap 的形态）
TEST_F(BatchMatmulL0OpDirectTest, Util_CollapseExpandBroadcastBatch_FoldWhenSlicedTransposedView)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const int64_t b = 4;
    const int64_t m = 4;
    const int64_t k = 16;
    const int64_t n = 16;
    const int64_t kFull = 8;
    const int64_t offset = 4;
    // storage {k,kFull}={16,8}：按列切出 m=4 后内两轴转置，视图 {b,m,k} stride {0,1,8}
    auto* storage = executor->AllocTensor({k, kFull}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(storage, nullptr);
    auto* self = executor->CreateView(storage, {b, m, k}, {k, kFull}, op::Strides({0, 1, kFull}), 0);
    ASSERT_NE(self, nullptr);
    self->SetViewOffset(offset); // 模拟 aclCreateTensor：完整 storage + 非零切片 offset
    auto* other = MakeTensor(executor, {b, k, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* out = MakeTensor(executor, {b, m, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(other, nullptr);
    ASSERT_NE(out, nullptr);
    auto* res = bmmu::CollapseExpandBroadcastBatch(self, other, out, executor);
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res->GetViewShape().GetDim(0), 1);
    EXPECT_EQ(res->GetViewShape().GetDim(1), m);
    EXPECT_EQ(res->GetViewShape().GetDim(2), k);
    EXPECT_EQ(res->GetViewOffset(), offset);                     // offset 只应用一次
    EXPECT_EQ(res->GetStorageShape().GetShapeSize(), k * kFull); // storage 未被 offset 缩掉
    EXPECT_EQ(res->GetViewFormat(), op::Format::FORMAT_ND);
    EXPECT_EQ(res->GetStorageFormat(), op::Format::FORMAT_ND);
}

// 内两轴转置、无 slice（offset=0）：折叠后 storage/offset 均保持不变
TEST_F(BatchMatmulL0OpDirectTest, Util_CollapseExpandBroadcastBatch_FoldWhenTransposedViewKeepsStorage)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const int64_t b = 4;
    const int64_t m = 4;
    const int64_t k = 16;
    const int64_t n = 16;
    const int64_t kFull = 8;
    auto* storage = executor->AllocTensor({k, kFull}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(storage, nullptr);
    auto* self = executor->CreateView(storage, {b, m, k}, {k, kFull}, op::Strides({0, 1, kFull}), 0);
    ASSERT_NE(self, nullptr);
    auto* other = MakeTensor(executor, {b, k, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* out = MakeTensor(executor, {b, m, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(other, nullptr);
    ASSERT_NE(out, nullptr);
    auto* res = bmmu::CollapseExpandBroadcastBatch(self, other, out, executor);
    ASSERT_NE(res, nullptr);
    EXPECT_EQ(res->GetViewShape().GetDim(0), 1);
    EXPECT_EQ(res->GetViewShape().GetDim(1), m);
    EXPECT_EQ(res->GetViewShape().GetDim(2), k);
    EXPECT_EQ(res->GetViewOffset(), 0);
    EXPECT_EQ(res->GetStorageShape().GetShapeSize(), k * kFull);
    EXPECT_EQ(res->GetViewFormat(), op::Format::FORMAT_ND);
}

// 对侧 batch=1（不提供完整 batch）-> 不折叠，保持原 tensor
TEST_F(BatchMatmulL0OpDirectTest, Util_CollapseExpandBroadcastBatch_KeepWhenOtherBatchIsOne)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const int64_t b = 4;
    const int64_t m = 2;
    const int64_t k = 8;
    const int64_t n = 16;
    auto* self = MakeUtBroadcastBatchSelf(executor, b, m, k);
    auto* mat2 = MakeTensor(executor, {1, k, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* out = MakeTensor(executor, {b, m, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    auto* res = bmmu::CollapseExpandBroadcastBatch(self, mat2, out, executor);
    EXPECT_EQ(res, self);
}

// 两侧都广播 -> 不折叠（否则输出 batch 退化为 1）
TEST_F(BatchMatmulL0OpDirectTest, Util_CollapseExpandBroadcastBatch_KeepWhenBothBroadcast)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const int64_t b = 4;
    const int64_t m = 2;
    const int64_t k = 8;
    const int64_t n = 16;
    auto* self = MakeUtBroadcastBatchSelf(executor, b, m, k);
    auto* mat2 = MakeUtBroadcastBatchMat2(executor, b, k, n);
    auto* out = MakeTensor(executor, {b, m, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(mat2, nullptr);
    ASSERT_NE(out, nullptr);
    auto* res = bmmu::CollapseExpandBroadcastBatch(self, mat2, out, executor);
    EXPECT_EQ(res, self);
}

// 维度 < 3 -> 直接返回
TEST_F(BatchMatmulL0OpDirectTest, Util_CollapseExpandBroadcastBatch_KeepWhenRankLt3)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const int64_t m = 2;
    const int64_t k = 8;
    const int64_t n = 16;
    auto* t2d = MakeTensor(executor, {m, k}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* o2d = MakeTensor(executor, {m, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(t2d, nullptr);
    ASSERT_NE(o2d, nullptr);
    auto* res = bmmu::CollapseExpandBroadcastBatch(t2d, t2d, o2d, executor);
    EXPECT_EQ(res, t2d);
}

// 对侧维度数不匹配 -> 直接返回
TEST_F(BatchMatmulL0OpDirectTest, Util_CollapseExpandBroadcastBatch_KeepWhenRankMismatch)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const int64_t b = 4;
    const int64_t m = 2;
    const int64_t k = 8;
    const int64_t n = 16;
    auto* self = MakeUtBroadcastBatchSelf(executor, b, m, k);
    auto* other2d = MakeTensor(executor, {k, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    auto* out = MakeTensor(executor, {b, m, n}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(other2d, nullptr);
    ASSERT_NE(out, nullptr);
    auto* res = bmmu::CollapseExpandBroadcastBatch(self, other2d, out, executor);
    EXPECT_EQ(res, self);
}

// out 为空 -> 直接返回
TEST_F(BatchMatmulL0OpDirectTest, Util_CollapseExpandBroadcastBatch_KeepWhenOutNull)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const int64_t b = 4;
    const int64_t m = 2;
    const int64_t k = 8;
    auto* self = MakeUtBroadcastBatchSelf(executor, b, m, k);
    auto* other = MakeTensor(executor, {b, m, k}, op::DataType::DT_FLOAT16, op::Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(other, nullptr);
    auto* res = bmmu::CollapseExpandBroadcastBatch(self, other, nullptr, executor);
    EXPECT_EQ(res, self);
}

TEST_F(BatchMatmulL0OpDirectTest, Dav3510StridedARequiresCompleteFinalMatrix)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND950);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    constexpr int64_t batch = 257;
    constexpr int64_t m = 64;
    constexpr int64_t k = 128;
    constexpr int64_t pitch = m * k + 32;
    constexpr int64_t offset = 7;
    constexpr int64_t size = offset + (batch - 1) * pitch + m * k;
    auto* storage = MakeTensor(executor.get(), {size}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* b = MakeTensor(executor.get(), {batch, k, m}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* out = MakeTensor(executor.get(), {batch, m, m}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(storage, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(out, nullptr);
    for (bool transposed : {false, true}) {
        const auto strides = transposed ? op::Strides({pitch, 1, m}) : op::Strides({pitch, k, 1});
        auto* a = executor->CreateView(storage, {batch, m, k}, {size}, strides, 0);
        ASSERT_NE(a, nullptr);
        a->SetViewOffset(offset);
        bool transpose = false;
        EXPECT_TRUE(bmmu::CanPassBatchStride(a, b, out, transpose));
        EXPECT_EQ(transpose, transposed);
        a->SetViewOffset(offset + 1);
        EXPECT_FALSE(bmmu::CanPassBatchStride(a, b, out, transpose));
    }
}

TEST_F(BatchMatmulL0OpDirectTest, Dav3510StridedARestoresLeadingSingleton)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND950);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    constexpr int64_t batch = 257;
    constexpr int64_t pitch = 64 * 128 + 32;
    auto* a = MakeViewTensor(executor.get(), op::DataType::DT_FLOAT, {batch, pitch}, {1, batch, 64, 128},
                             op::Strides({batch * pitch, pitch, 128, 1}));
    auto* b = MakeTensor(executor.get(), {1, batch, 128, 64}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto* out = MakeTensor(executor.get(), {1, batch, 64, 64}, op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(out, nullptr);
    a->SetViewOffset(7);
    bool transpose = false;
    ASSERT_TRUE(bmmu::CanPassBatchStride(a, b, out, transpose));
    EXPECT_FALSE(transpose);
    const auto* result = bmmunn::ExecBmmOpWithBiasV2(a, b, nullptr, out, kCubeMathKeepDtype, executor.get());
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result->GetViewShape(), out->GetViewShape());
}
