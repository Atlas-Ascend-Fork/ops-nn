/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <vector>
#include <array>
#include "gtest/gtest.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

#include "../../../op_api/aclnn_gather_v3.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2GatherV3Test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "gather_v3_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "gather_v3_test TearDown" << endl; }
};

TEST_F(l2GatherV3Test, case_1)
{
    auto tensorWeightDesc = TensorDesc({10, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOutDesc = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t dim = 0;
    int64_t batchDims = 0;
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnGatherV3, // host api第二段接口名称
                        INPUT(tensorWeightDesc, dim, tensorIndicesDesc, batchDims, mode), // host api输入
                        OUTPUT(tensorOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
    ut.TestPrecision();
}

// indice nullptr
TEST_F(l2GatherV3Test, case_2)
{
    auto tensorWeightDesc = TensorDesc({10, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = nullptr;
    auto tensorOutDesc = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    int64_t dim = 0;
    int64_t batchDims = 0;
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnGatherV3, // host api第二段接口名称
                        INPUT(tensorWeightDesc, dim, tensorIndicesDesc, batchDims, mode), // host api输入
                        OUTPUT(tensorOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// weight nullptr
TEST_F(l2GatherV3Test, case_3)
{
    auto tensorWeightDesc = nullptr;
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOutDesc = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    int64_t dim = 0;
    int64_t batchDims = 0;
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnGatherV3, // host api第二段接口名称
                        INPUT(tensorWeightDesc, dim, tensorIndicesDesc, batchDims, mode), // host api输入
                        OUTPUT(tensorOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// out nullptr
TEST_F(l2GatherV3Test, case_4)
{
    auto tensorWeightDesc = TensorDesc({10, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOutDesc = nullptr;

    int64_t dim = 0;
    int64_t batchDims = 0;
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnGatherV3, // host api第二段接口名称
                        INPUT(tensorWeightDesc, dim, tensorIndicesDesc, batchDims, mode), // host api输入
                        OUTPUT(tensorOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// indices support int64, weight support float16
TEST_F(l2GatherV3Test, case_5)
{
    auto tensorWeightDesc = TensorDesc({10, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 5).Value(vector<int>{1, 2, 3, 4});
    auto tensorOutDesc = TensorDesc({4, 3}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t dim = 0;
    int64_t batchDims = 0;
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnGatherV3, // host api第二段接口名称
                        INPUT(tensorWeightDesc, dim, tensorIndicesDesc, batchDims, mode), // host api输入
                        OUTPUT(tensorOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
    ut.TestPrecision();
}

// 8D self + 2D index 构造 9D out，超过维度上限8，应在参数校验层拒绝
TEST_F(l2GatherV3Test, case_6_out_dimNum_gt_8)
{
    auto tensorWeightDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({2, 2}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int>{0, 1, 0, 1});
    auto tensorOutDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t dim = 0;
    int64_t batchDims = 0;
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnGatherV3, // host api第二段接口名称
                        INPUT(tensorWeightDesc, dim, tensorIndicesDesc, batchDims, mode), // host api输入
                        OUTPUT(tensorOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 8D self + 1D index 得到 8D out，维度边界合法
TEST_F(l2GatherV3Test, case_7_out_dimNum_boundary_8d)
{
    auto tensorWeightDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensorIndicesDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).Value(vector<int>{1});
    auto tensorOutDesc = TensorDesc({1, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);

    int64_t dim = 0;
    int64_t batchDims = 0;
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnGatherV3, // host api第二段接口名称
                        INPUT(tensorWeightDesc, dim, tensorIndicesDesc, batchDims, mode), // host api输入
                        OUTPUT(tensorOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// Ascend950(Regbase)架构 + weight为带offset的视图输入, 覆盖IsRegbase分支CreateView透传offset
TEST_F(l2GatherV3Test, case_8_regbase_view_offset)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    vector<int64_t> weightDims = {10, 3};
    vector<int64_t> weightStorageDims = {11, 3};
    auto tensorWeightDesc = TensorDesc(weightDims, ACL_FLOAT, ACL_FORMAT_ND, {}, 3, weightStorageDims);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int>{1, 2, 3, 4});
    auto tensorOutDesc = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    int64_t dim = 0;
    int64_t batchDims = 0;
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnGatherV3, // host api第二段接口名称
                        INPUT(tensorWeightDesc, dim, tensorIndicesDesc, batchDims, mode), // host api输入
                        OUTPUT(tensorOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// Ascend950(Regbase)架构 + weight视图offset字节偏移按16字节对齐(float offset=4, 4*4B=16B),
// 位宽提升后访问必对齐, 不走CreateView保持原GatherV2直连路径
TEST_F(l2GatherV3Test, case_9_regbase_view_offset_aligned)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    vector<int64_t> weightDims = {10, 3};
    vector<int64_t> weightStorageDims = {12, 3};
    auto tensorWeightDesc = TensorDesc(weightDims, ACL_FLOAT, ACL_FORMAT_ND, {}, 4, weightStorageDims);
    auto tensorIndicesDesc = TensorDesc({4}, ACL_INT32, ACL_FORMAT_ND).Value(vector<int>{1, 2, 3, 4});
    auto tensorOutDesc = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    int64_t dim = 0;
    int64_t batchDims = 0;
    int64_t mode = 1;

    auto ut = OP_API_UT(aclnnGatherV3, // host api第二段接口名称
                        INPUT(tensorWeightDesc, dim, tensorIndicesDesc, batchDims, mode), // host api输入
                        OUTPUT(tensorOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2GatherV3Test, reports_invalid_batch_dims_before_output_shape)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    const auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    const auto index = TensorDesc({2, 5}, ACL_INT32, ACL_FORMAT_ND);
    const auto out = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnGatherV3, INPUT(self, int64_t{1}, index, int64_t{3}, int64_t{1}), OUTPUT(out));

    auto& manager = ErrorManager::GetInstance();
    manager.GenWorkStreamIdDefault();
    (void)manager.GetRawErrorMessages();
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    std::vector<ErrorManager::ErrorItem> reports;
    for (const auto& report : manager.GetRawErrorMessages()) {
        if (report.error_id.compare(0, 2, "EZ") == 0) {
            reports.push_back(report);
        }
    }
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports.front().error_id, "EZ1001");
    EXPECT_NE(reports.front().error_message.find("batchDims must be in [-2, 2], but got 3"), std::string::npos);
}

TEST_F(l2GatherV3Test, reports_batch_dims_larger_than_dim_or_self_rank)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    const auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    const auto index = TensorDesc({2, 5}, ACL_INT32, ACL_FORMAT_ND);
    const auto out = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto& manager = ErrorManager::GetInstance();
    for (int64_t batchDims : {1, 2}) {
        SCOPED_TRACE(batchDims);
        manager.GenWorkStreamIdDefault();
        (void)manager.GetRawErrorMessages();
        auto ut = OP_API_UT(aclnnGatherV3, INPUT(self, int64_t{0}, index, batchDims, int64_t{1}), OUTPUT(out));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

        const auto reports = manager.GetRawErrorMessages();
        const auto firstOpReport = std::find_if(
            reports.begin(), reports.end(), [](const auto& item) { return item.error_id.compare(0, 2, "EZ") == 0; });
        ASSERT_NE(firstOpReport, reports.end());
        EXPECT_EQ(firstOpReport->error_id, "EZ1001");
        const char* expected = batchDims == 1 ? "batchDims 1 must be less than or equal to dim 0" :
                                                "batchDims 2 must be less than self rank 2";
        EXPECT_NE(firstOpReport->error_message.find(expected), std::string::npos);
    }
}
