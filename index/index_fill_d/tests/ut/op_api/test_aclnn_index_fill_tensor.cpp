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
#include <complex>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_index_fill_tensor.h"
#include "opdev/platform.h"
#include "aclnn/acl_meta.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_index_fill_tensor_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "index_fill_tensor_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "index_fill_tensor_test TearDown" << endl; }
};

namespace {
void CheckIndexFillTensorBounds(int64_t dim, const vector<int64_t>& indices, aclnnStatus expected)
{
    auto self = TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 8);
    auto index = IntArrayDesc(indices);
    auto value = ScalarDesc(static_cast<int32_t>(-1));
    auto out = TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND);

    auto outOfPlace = OP_API_UT(aclnnIndexFillTensor, INPUT(self, dim, index, value), OUTPUT(out));
    auto inPlace = OP_API_UT(aclnnInplaceIndexFillTensor, INPUT(self, dim, index, value), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(outOfPlace.TestGetWorkspaceSize(&workspaceSize), expected);
    EXPECT_EQ(inPlace.TestGetWorkspaceSize(&workspaceSize), expected);
}
} // namespace

TEST_F(l2_index_fill_tensor_test, AcceptsEmptyIndexOnNegativeAxis)
{
    CheckIndexFillTensorBounds(-1, {}, ACLNN_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, AcceptsBothIndexBoundsOnFirstAxis)
{
    CheckIndexFillTensorBounds(-2, {-2, 1}, ACLNN_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, AcceptsRepeatedAndEquivalentIndices)
{
    CheckIndexFillTensorBounds(-1, {-4, 0, 0, -1, 3}, ACLNN_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, RejectsIndexEqualToAxisSize)
{
    CheckIndexFillTensorBounds(1, {0, 4}, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_fill_tensor_test, RejectsIndexJustBelowNegativeBound)
{
    CheckIndexFillTensorBounds(-1, {-4, -5}, ACLNN_ERR_PARAM_INVALID);
}

// 正常场景 self:int32 fillVal:int32
TEST_F(l2_index_fill_tensor_test, test_index_fill_support_int32_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);
    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_support_float16_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<float>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<float>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_support_float32_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<float>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<float>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 正常场景 self:int32 fillVal:float
TEST_F(l2_index_fill_tensor_test, test_index_fill_int32_float16_cast_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<float>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_int32_float32_cast_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<float>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_float16_int32_cast_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<float>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_float32_int32_cast_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<float>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// format test:HWCN
TEST_F(l2_index_fill_tensor_test, test_index_fill_support_hwcn_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_HWCN)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_support_ncdhw_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_NCDHW)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_support_ndhwc_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_NDHWC)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_support_nhwc_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_NHWC)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_support_nchw_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_NCHW)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// dim < 0
TEST_F(l2_index_fill_tensor_test, test_index_fill_support_minus_dim_out)
{
    int64_t dim = -1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_NCHW)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// index < 0
TEST_F(l2_index_fill_tensor_test, test_index_fill_negative_index)
{
    int64_t dim = -1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_NCHW)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, -1});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_exceed_negative_index)
{
    int64_t dim = -1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_NCHW)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, -5});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// self.dim > 8
TEST_F(l2_index_fill_tensor_test, test_index_fill_max_dim_overflow_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_support_bool_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{false, true, false, true, false, false});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, Ascend910B2_test_index_fill_support_bf16_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_not_support_complex64_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_not_support_complex128_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_COMPLEX128, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 入参self为空tensor的场景
TEST_F(l2_index_fill_tensor_test, test_index_fill_support_self_empty_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_NCHW)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// input is nullptr
TEST_F(l2_index_fill_tensor_test, test_index_fill_input_nullptr_out)
{
    int64_t dim = 1;
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(nullptr, dim, index, fillVal), OUTPUT(nullptr));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// output is nullptr
TEST_F(l2_index_fill_tensor_test, test_index_fill_output_nullptr_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(nullptr));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// output shape is not equal input shape
TEST_F(l2_index_fill_tensor_test, test_index_fill_output_shape_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto tensor_output = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND)
                             .ValueRange(-10, 10)
                             .Value(vector<int32_t>{3, 4, 9, 6});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(tensor_output));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// output dtype is not equal input dtype
TEST_F(l2_index_fill_tensor_test, test_index_fill_output_input_dtype_not_match)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto tensor_output = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND)
                             .ValueRange(-10, 10)
                             .Value(vector<int32_t>{3, 4, 9, 6});
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(tensor_output));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// input dim is greater than self dim
TEST_F(l2_index_fill_tensor_test, test_index_fill_dim_out)
{
    int64_t dim = 5;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto tensor_output = TensorDesc(tensor_self);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(tensor_output));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// abs(input dim) is greater than self dim
TEST_F(l2_index_fill_tensor_test, test_index_fill_abs_dim_out)
{
    int64_t dim = -5;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto tensor_output = TensorDesc(tensor_self);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(tensor_output));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// index array is empty
TEST_F(l2_index_fill_tensor_test, test_index_fill_index_empty_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);
    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// index value is out of range
TEST_F(l2_index_fill_tensor_test, test_index_fill_index_illegal_out)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                           .ValueRange(-10, 10)
                           .Value(vector<int32_t>{3, 4, 9, 6, 7, 11});
    auto index = IntArrayDesc(vector<int64_t>{0, 7});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);
    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// self非空且out与self形状一致的场景
TEST_F(l2_index_fill_tensor_test, test_index_fill_self8x3_out8x3)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({8, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// self非空且out形状与self不一致的场景
TEST_F(l2_index_fill_tensor_test, test_index_fill_self8x3_out5x3)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({8, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto tensor_output = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(tensor_output));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// self为空tensor且out形状与self不一致的场景
TEST_F(l2_index_fill_tensor_test, test_index_fill_self0x3_out5x3)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({0, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto tensor_output = TensorDesc({5, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(tensor_output));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// self为空tensor且out与self形状一致的场景
TEST_F(l2_index_fill_tensor_test, test_index_fill_self0x3_out0x3)
{
    int64_t dim = 1;
    auto tensor_self = TensorDesc({0, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<int32_t>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// DAV_9201（960DT）分支：覆盖 CheckDtypeValid 的 960DT 分支和 AiCore 派发
TEST_F(l2_index_fill_tensor_test, test_index_fill_arch_960dt)
{
    op::NpuArchManager arch(NpuArch::DAV_9201);
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<float>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// DAV_9202（960PR）分支：覆盖 CheckDtypeValid 的 960PR 分支
TEST_F(l2_index_fill_tensor_test, test_index_fill_arch_960pr)
{
    op::NpuArchManager arch(NpuArch::DAV_9202);
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<float>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// DAV_3510（950）分支：覆盖 GetWorkspaceSize 中 IsRegbase + DTYPE_950 的短路条件
TEST_F(l2_index_fill_tensor_test, test_index_fill_arch_950_regbase)
{
    op::NpuArchManager arch(NpuArch::DAV_3510);
    int64_t dim = 1;
    auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<float>(1));
    auto output_tensor = TensorDesc(tensor_self);

    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensor_self, dim, index, fillVal), OUTPUT(output_tensor));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_nz_format_logs_warning)
{
    int64_t dim = 1;
    auto tensorSelf = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(static_cast<float>(1));
    auto outputTensor = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensorSelf, dim, index, fillVal), OUTPUT(outputTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_fp4_dtype_mismatch_rejected)
{
    op::NpuArchManager arch(NpuArch::DAV_9201);
    int64_t dim = 0;
    auto tensorSelf = TensorDesc({2, 3}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto index = IntArrayDesc(vector<int64_t>{0});
    auto fillVal = ScalarDesc(1.0f);
    auto outputTensor = TensorDesc({2, 3}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensorSelf, dim, index, fillVal), OUTPUT(outputTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_arch_960pr_dtype_check)
{
    op::NpuArchManager arch(NpuArch::DAV_9202);
    int64_t dim = 1;
    auto tensorSelf = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(1.0f);
    auto outputTensor = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensorSelf, dim, index, fillVal), OUTPUT(outputTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_arch_950_regbase_dtype_check)
{
    op::NpuArchManager arch(NpuArch::DAV_3510);
    int64_t dim = 1;
    auto tensorSelf = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(1.0f);
    auto outputTensor = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensorSelf, dim, index, fillVal), OUTPUT(outputTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_arch_310p_default_support_list)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND310P);
    int64_t dim = 1;
    auto tensorSelf = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(1.0f);
    auto outputTensor = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensorSelf, dim, index, fillVal), OUTPUT(outputTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_arch_960dt_uses_aicore_path)
{
    op::NpuArchManager arch(NpuArch::DAV_9201);
    int64_t dim = 1;
    auto tensorSelf = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0, 2});
    auto fillVal = ScalarDesc(1.0f);
    auto outputTensor = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensorSelf, dim, index, fillVal), OUTPUT(outputTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_comm_input_null_returns_error)
{
    EXPECT_EQ(aclnnIndexFillTensorGetWorkspaceSize(nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr),
              ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_second_phase_null_executor_returns_error)
{
    EXPECT_EQ(aclnnIndexFillTensor(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnInplaceIndexFillTensor(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_index_fill_tensor_test, test_index_fill_complex_value_rejected)
{
    auto tensorSelf = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto index = IntArrayDesc(vector<int64_t>{0});
    std::complex<float> complexValue(1.0f, 0.0f);
    aclScalar* fillVal = aclCreateScalar(&complexValue, ACL_COMPLEX64);
    ASSERT_NE(fillVal, nullptr);
    auto outputTensor = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndexFillTensor, INPUT(tensorSelf, 0, index, fillVal), OUTPUT(outputTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}
