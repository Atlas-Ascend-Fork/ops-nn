/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include <gtest/gtest.h>

#include "../../../op_api/aclnn_bucketize.h"
#include "op_api_ut_common/inner/types.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;
using namespace op;

class L2BucketizeTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "bucketize_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "bucketize_test TearDown" << endl; }
};

static aclnnStatus RunBucketize(const TensorDesc& self, const TensorDesc& boundaries, bool outInt32, bool right,
                                const TensorDesc& out, aclnnStatus expected)
{
    SocVersionManager soc(SocVersion::ASCEND950);
    auto ut = OP_API_UT(aclnnBucketize, INPUT(self, boundaries, outInt32, right), OUTPUT(out));
    uint64_t workspaceSize = 0;
    aclnnStatus ret = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(ret, expected);
    return ret;
}

TEST_F(L2BucketizeTest, null_self_rejected)
{
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    SocVersionManager soc(SocVersion::ASCEND950);
    auto ut = OP_API_UT(aclnnBucketize, INPUT(static_cast<aclTensor*>(nullptr), boundaries, false, false), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(L2BucketizeTest, null_boundaries_rejected)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    SocVersionManager soc(SocVersion::ASCEND950);
    auto ut = OP_API_UT(aclnnBucketize, INPUT(self, static_cast<aclTensor*>(nullptr), false, false), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(L2BucketizeTest, null_out_rejected)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    SocVersionManager soc(SocVersion::ASCEND950);
    auto ut = OP_API_UT(aclnnBucketize, INPUT(self, boundaries, false, false),
                        OUTPUT(static_cast<aclTensor*>(nullptr)));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(L2BucketizeTest, unsupported_platform_rejected)
{
    SocVersionManager soc(SocVersion::ASCEND910);
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBucketize, INPUT(self, boundaries, false, false), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_INNER);
}

TEST_F(L2BucketizeTest, unsupported_self_dtype_rejected)
{
    auto self = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, false, false, out, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2BucketizeTest, unsupported_boundaries_dtype_rejected)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, false, false, out, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2BucketizeTest, out_int32_dtype_mismatch_rejected)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, false, false, out, ACLNN_ERR_PARAM_INVALID);
    auto out64 = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, true, false, out64, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2BucketizeTest, boundaries_not_1d_rejected)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, false, false, out, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2BucketizeTest, output_shape_mismatch_rejected)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({3, 2}, ACL_INT64, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, false, false, out, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2BucketizeTest, rank_exceeds_max_rejected)
{
    auto self = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8, 9}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8, 9}, ACL_INT64, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, false, false, out, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2BucketizeTest, empty_self_success)
{
    auto self = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({0, 3}, ACL_INT64, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, false, false, out, ACL_SUCCESS);
}

TEST_F(L2BucketizeTest, empty_boundaries_fill_success)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, true, false, out, ACL_SUCCESS);
}

TEST_F(L2BucketizeTest, float_int32_out_success)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, true, false, out, ACL_SUCCESS);
    RunBucketize(self, boundaries, true, true, out, ACL_SUCCESS);
}

TEST_F(L2BucketizeTest, float_int64_out_success)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, false, false, out, ACL_SUCCESS);
    RunBucketize(self, boundaries, false, true, out, ACL_SUCCESS);
}

TEST_F(L2BucketizeTest, mixed_dtypes_promote_success)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, false, false, out, ACL_SUCCESS);
}

TEST_F(L2BucketizeTest, int_types_success)
{
    auto self = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    auto out = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, true, false, out, ACL_SUCCESS);
}

TEST_F(L2BucketizeTest, non_contiguous_inputs_success)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {3, 2});
    auto boundaries = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND, {1, 2}, 0, {3, 2});
    RunBucketize(self, boundaries, false, false, out, ACL_SUCCESS);
}

TEST_F(L2BucketizeTest, scalar_self_success)
{
    auto self = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto boundaries = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    auto out = TensorDesc({}, ACL_INT64, ACL_FORMAT_ND);
    RunBucketize(self, boundaries, false, false, out, ACL_SUCCESS);
}

TEST_F(L2BucketizeTest, launch_null_executor) { EXPECT_NE(aclnnBucketize(nullptr, 0, nullptr, nullptr), ACL_SUCCESS); }
