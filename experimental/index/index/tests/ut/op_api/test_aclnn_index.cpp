/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../op_api/aclnn_index_v2.h"
#include <gtest/gtest.h>
#include <memory>
#include <vector>
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"

using namespace op;
using namespace std;

class TestAclnnIndex : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "aclnn_index_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "aclnn_index_test TearDown" << std::endl; }
};

TEST_F(TestAclnnIndex, l2_index_normal_fp32_int64_index)
{
    auto selfDesc = TensorDesc({30, 10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indexDesc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 29);
    auto indicesDesc = TensorListDesc({indexDesc});
    auto outDesc = TensorDesc({5, 10}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(TestAclnnIndex, l2_index_normal_int32_broadcast_indices)
{
    auto selfDesc = TensorDesc({8, 9, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 4);
    auto index0Desc = TensorDesc({2, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 7);
    auto index1Desc = TensorDesc({1, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 8);
    auto indicesDesc = TensorListDesc({index0Desc, index1Desc});
    auto outDesc = TensorDesc({2, 3, 4}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(TestAclnnIndex, l2_index_bool_index_uses_aicpu_path)
{
    auto selfDesc = TensorDesc({4, 5}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indexDesc = TensorDesc({4, 5}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indicesDesc = TensorListDesc({indexDesc});
    auto outDesc = TensorDesc({6}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(TestAclnnIndex, l2_index_empty_self_success)
{
    auto selfDesc = TensorDesc({0, 10}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indexDesc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indicesDesc = TensorListDesc({indexDesc});
    auto outDesc = TensorDesc({5, 10}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(TestAclnnIndex, l2_index_indices_beyond_self_rank_success)
{
    auto selfDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indexDesc = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 2);
    auto indicesDesc = TensorListDesc({indexDesc, indexDesc});
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(TestAclnnIndex, l2_index_null_self)
{
    auto indexDesc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 4);
    auto indicesDesc = TensorListDesc({indexDesc});
    auto outDesc = TensorDesc({5, 10}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(nullptr, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(TestAclnnIndex, l2_index_output_dtype_mismatch)
{
    auto selfDesc = TensorDesc({30, 10}, ACL_INT8, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indexDesc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 29);
    auto indicesDesc = TensorListDesc({indexDesc});
    auto outDesc = TensorDesc({5, 10}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(TestAclnnIndex, l2_index_unsupported_index_dtype)
{
    auto selfDesc = TensorDesc({30, 10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indexDesc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 29);
    auto indicesDesc = TensorListDesc({indexDesc});
    auto outDesc = TensorDesc({5, 10}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(TestAclnnIndex, l2_index_output_shape_mismatch)
{
    auto selfDesc = TensorDesc({30, 10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indexDesc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 29);
    auto indicesDesc = TensorListDesc({indexDesc});
    auto outDesc = TensorDesc({5, 9}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(TestAclnnIndex, l2_index_rank_over_8)
{
    auto selfDesc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indexDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 0);
    auto indicesDesc = TensorListDesc({indexDesc});
    auto outDesc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(TestAclnnIndex, l2_index_private_format_rejected)
{
    auto selfDesc = TensorDesc({30, 10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto indexDesc = TensorDesc({5}, ACL_INT64, ACL_FORMAT_FRACTAL_NZ).ValueRange(0, 29);
    auto indicesDesc = TensorListDesc({indexDesc});
    auto outDesc = TensorDesc({5, 10}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, indicesDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(TestAclnnIndex, index_950_preserves_unindexed_axes)
{
    SocVersionManager soc(SocVersion::ASCEND950);
    NpuArchManager arch(NpuArch::DAV_3510);
    auto self = TensorDesc({3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto empty = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto indices = TensorListDesc({empty, index});
    auto out = TensorDesc({3, 2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndex, INPUT(self, indices), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(TestAclnnIndex, index_910b_rejects_complex64)
{
    SocVersionManager soc(SocVersion::ASCEND910B);
    NpuArchManager arch(NpuArch::DAV_2201);
    auto self = TensorDesc({3, 4}, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(int64_t{1}, int64_t{4});
    auto index = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 2);
    auto indices = TensorListDesc({index});
    auto out = TensorDesc({2, 4}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnIndex, INPUT(self, indices), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(TestAclnnIndex, index_950_success_complex64_bool)
{
    SocVersionManager soc(SocVersion::ASCEND950);
    NpuArchManager arch(NpuArch::DAV_3510);
    constexpr int64_t selfRowNum = 4;
    constexpr int64_t selfColNum = 3;
    constexpr int64_t selectedRowNum = 2;
    constexpr int64_t inputValueUpperBound = 4;
    constexpr int64_t boolValueUpperBound = 2;
    vector<int64_t> selfShape = {selfRowNum, selfColNum};
    vector<int64_t> indicesShape = {selfRowNum};
    vector<int64_t> outShape = {selectedRowNum, selfColNum};

    auto selfDesc = TensorDesc(selfShape, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(int64_t{1}, inputValueUpperBound);
    auto indicesDesc = TensorDesc(indicesShape, ACL_BOOL, ACL_FORMAT_ND).ValueRange(int64_t{0}, boolValueUpperBound);
    auto tensorListDesc = TensorListDesc({indicesDesc});
    auto outDesc = TensorDesc(outShape, ACL_COMPLEX64, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, tensorListDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(TestAclnnIndex, index_950_contiguous_view_offset)
{
    SocVersionManager soc(SocVersion::ASCEND950);
    NpuArchManager arch(NpuArch::DAV_3510);
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND, {}, 1, {5});
    vector<int32_t> indices = {0, 1};
    auto indicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND, {}, 1, {3}).Value(indices);
    auto tensorListDesc = TensorListDesc({indicesDesc, indicesDesc});
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, tensorListDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

TEST_F(TestAclnnIndex, index_950_non_contiguous_indices_create_view_failed)
{
    SocVersionManager soc(SocVersion::ASCEND950);
    NpuArchManager arch(NpuArch::DAV_3510);
    auto selfDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 4);
    auto invalidIndicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND, {2}, 5, {4});
    auto indicesDesc = TensorDesc({2}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int32_t>{0, 1});
    auto tensorListDesc = TensorListDesc({invalidIndicesDesc, indicesDesc});
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, tensorListDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_INNER_NULLPTR);
}

TEST_F(TestAclnnIndex, index_950_zero_dim_self_rejected)
{
    SocVersionManager soc(SocVersion::ASCEND950);
    NpuArchManager arch(NpuArch::DAV_3510);
    auto selfDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(7, 7);
    auto indicesDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int64_t>{0});
    auto tensorListDesc = TensorListDesc({indicesDesc});
    auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnIndex, INPUT(selfDesc, tensorListDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(TestAclnnIndex, index_950_materializes_views_outside_supported_index_ranks)
{
    SocVersionManager soc(SocVersion::ASCEND950);
    NpuArchManager arch(NpuArch::DAV_3510);
    auto self = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {2, 2}).ToAclType();
    for (size_t rank : {0, 1, 4, 5, 8}) {
        SCOPED_TRACE(rank);
        vector<int64_t> shape(rank, 1);
        if (rank > 0) {
            shape.back() = 2;
        }
        auto index = TensorDesc(shape, ACL_INT64, ACL_FORMAT_ND);
        auto indices = TensorListDesc({index, index}).ToAclType();
        auto out = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        uint64_t workspaceSize = 0;
        aclOpExecutor* raw = nullptr;
        auto status = aclnnIndexGetWorkspaceSize(self.get(), indices.get(), out.get(), &workspaceSize, &raw);
        std::unique_ptr<aclOpExecutor> executor(raw);
        ASSERT_EQ(status, ACLNN_SUCCESS);
        ASSERT_NE(executor.get(), nullptr);
        // Launcher stubs do not execute the gather. Inspect the prepared input instead.
        bool materialized = false;
        for (const auto* tensor : executor->allocatedTensorList_) {
            if (tensor->GetDataType() == DataType::DT_FLOAT && tensor->GetViewShape() == self->GetViewShape() &&
                IsContiguous(tensor) && tensor->GetStorage() != self->GetStorage()) {
                materialized = true;
            }
        }
        EXPECT_EQ(materialized, rank == 0 || rank > 4);
    }
}
