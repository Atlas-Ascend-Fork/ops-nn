/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_unsorted_segment_sum.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class UnsortedSegmentSumOpApiTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

namespace {
aclnnStatus RunGetWorkspaceSize(const vector<int64_t>& xShape, const vector<int64_t>& idsShape, int64_t numSegments,
                                const vector<int64_t>& outShape, uint64_t* workspaceSize = nullptr)
{
    auto xDesc = TensorDesc(xShape, ACL_FLOAT, ACL_FORMAT_ND);
    auto idsDesc = TensorDesc(idsShape, ACL_INT32, ACL_FORMAT_ND);
    auto outDesc = TensorDesc(outShape, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnUnsortedSegmentSum, INPUT(xDesc, idsDesc, numSegments), OUTPUT(outDesc));
    uint64_t size = 0;
    auto ret = ut.TestGetWorkspaceSize(&size);
    if (workspaceSize != nullptr) {
        *workspaceSize = size;
    }
    return ret;
}
} // namespace

TEST_F(UnsortedSegmentSumOpApiTest, rejects_mismatched_out_shape)
{
    // out tail dim is smaller than x tail dim, which previously risked out-of-bounds writes.
    EXPECT_EQ(RunGetWorkspaceSize({8, 64}, {8}, 8, {8, 32}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunGetWorkspaceSize({8, 64}, {8}, 8, {512}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunGetWorkspaceSize({8, 64}, {8}, 8, {8, 64, 1}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunGetWorkspaceSize({8, 64}, {8}, 8, {4, 64}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunGetWorkspaceSize({2, 4, 16}, {2, 4}, 6, {6, 8}), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(UnsortedSegmentSumOpApiTest, accepts_matching_out_shape)
{
    uint64_t workspaceSize = 0;
    EXPECT_EQ(RunGetWorkspaceSize({8, 64}, {8}, 8, {8, 64}, &workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(RunGetWorkspaceSize({2, 4, 16}, {2, 4}, 6, {6, 16}), ACLNN_SUCCESS);
}

TEST_F(UnsortedSegmentSumOpApiTest, validates_out_shape_for_empty_tensors)
{
    // x is empty and out is non-empty: legal empty tensor must be accepted and invalid shapes rejected.
    EXPECT_EQ(RunGetWorkspaceSize({0, 64}, {0}, 8, {8, 64}), ACLNN_SUCCESS);
    EXPECT_EQ(RunGetWorkspaceSize({0, 64}, {0}, 8, {8, 32}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunGetWorkspaceSize({0, 64}, {0}, 8, {4, 64}), ACLNN_ERR_PARAM_INVALID);

    // out is empty: still must match the deduced output shape.
    uint64_t workspaceSize = 1;
    EXPECT_EQ(RunGetWorkspaceSize({8, 0}, {8}, 8, {8, 0}, &workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
    EXPECT_EQ(RunGetWorkspaceSize({8, 0}, {8}, 8, {4, 0}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(RunGetWorkspaceSize({8, 0}, {8}, 8, {8}), ACLNN_ERR_PARAM_INVALID);
}
