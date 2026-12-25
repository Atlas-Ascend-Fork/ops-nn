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
#include "op_host/op_const_def_nn.h"

#include "../../../op_api/aclnn_scatter_nd_update.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;

class l2_scatter_nd_update_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "ScatterNdUpdate Test Setup" << endl; }
    static void TearDownTestCase() { cout << "ScatterNdUpdate Test TearDown" << endl; }
};

TEST_F(l2_scatter_nd_update_test, supports_index_depth_eight_on_regbase)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    const auto varRef = TensorDesc({2, 3, 2, 4, 3, 2, 3, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    const auto indices = TensorDesc({1, 8}, ACL_INT64, ACL_FORMAT_ND);
    const auto updates = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef, indices, updates), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_scatter_nd_update_test, case_1)
{
    auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
}

// 空tensor
TEST_F(l2_scatter_nd_update_test, case_2)
{
    auto varRef_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// checkNotNull self index src
TEST_F(l2_scatter_nd_update_test, case_3)
{
    auto varRef_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(nullptr, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut2 = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, nullptr, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    workspaceSize = 0;
    aclRet = ut2.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut3 = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, nullptr), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    workspaceSize = 0;
    aclRet = ut3.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckDtypeValid for self and src
TEST_F(l2_scatter_nd_update_test, case_5)
{
    vector<aclDataType> ValidList = {ACL_FLOAT, ACL_FLOAT16, ACL_BOOL, ACL_DT_UNDEFINED};

    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto varRef_desc = TensorDesc({3, 3, 3}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 1);
        auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
        auto updates_desc = TensorDesc({2}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 1);
        auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        if (ValidList[i] != ACL_DT_UNDEFINED) {
            EXPECT_EQ(aclRet, ACL_SUCCESS);

        } else {
            EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

// CheckDtypeValid for index
TEST_F(l2_scatter_nd_update_test, case_6)
{
    vector<aclDataType> ValidList = {ACL_INT32, ACL_INT64, ACL_DT_UNDEFINED};

    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
        auto indice_desc = TensorDesc({2, 3}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 3);
        auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
        auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        if (ValidList[i] != ACL_DT_UNDEFINED) {
            EXPECT_EQ(aclRet, ACL_SUCCESS);

        } else {
            EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

// CheckDtype different dtype of input
TEST_F(l2_scatter_nd_update_test, case_7)
{
    auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 910B
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_8)
{
    auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
}

// 空tensor
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_9)
{
    auto varRef_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// checkNotNull self index src
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_10)
{
    auto varRef_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto indice_desc = TensorDesc({0}, ACL_INT64, ACL_FORMAT_ND);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(nullptr, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut2 = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, nullptr, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    workspaceSize = 0;
    aclRet = ut2.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut3 = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, nullptr), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    workspaceSize = 0;
    aclRet = ut3.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckDtypeValid for self and src
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_12)
{
    vector<aclDataType> ValidList = {ACL_FLOAT, ACL_FLOAT16, ACL_BOOL, ACL_BF16, ACL_INT64, ACL_DT_UNDEFINED};

    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto varRef_desc = TensorDesc({3, 3, 3}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 1);
        auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
        auto updates_desc = TensorDesc({2}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 1);
        auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        if (ValidList[i] != ACL_DT_UNDEFINED) {
            EXPECT_EQ(aclRet, ACL_SUCCESS);

        } else {
            EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

// CheckDtypeValid for index
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_13)
{
    vector<aclDataType> ValidList = {ACL_INT32, ACL_INT64, ACL_DT_UNDEFINED};

    int length = ValidList.size();
    for (int i = 0; i < length; i++) {
        auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
        auto indice_desc = TensorDesc({2, 3}, ValidList[i], ACL_FORMAT_ND).ValueRange(0, 3);
        auto updates_desc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
        auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        if (ValidList[i] != ACL_DT_UNDEFINED) {
            EXPECT_EQ(aclRet, ACL_SUCCESS);

        } else {
            EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

// CheckDtype different dtype of input
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_14)
{
    auto varRef_desc = TensorDesc({3, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// arch22 view: var.stride[0] 大于连续期望，indexDim=1，indices=int32
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_view_stride0_indexdim1_int32)
{
    // view shape {3, 4}，contiguous stride[0]=4，这里 stride[0]=8 来自更大 storage 的窄视
    auto varRef_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND, {8, 1}, 0, {6, 4}).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// arch22 view: indexDim=2，indices=int64
TEST_F(l2_scatter_nd_update_test, ascend910B2_case_view_stride0_indexdim2_int64)
{
    // view shape {3, 4, 5}，contiguous stride[0]=20，这里 stride[0]=40
    auto varRef_desc = TensorDesc({3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND, {40, 5, 1}, 0, {6, 4, 5}).ValueRange(0, 1);
    auto indice_desc = TensorDesc({2, 2}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    auto updates_desc = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef_desc, indice_desc, updates_desc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_scatter_nd_update_test, rejects_noncontiguous_hifloat4_updates)
{
    op::NpuArchManager archManager(NpuArch::DAV_9201);
    const auto dtype = static_cast<aclDataType>(Ops::NN::DT_HIFLOAT4);
    const auto var = TensorDesc({4, 8}, dtype, ACL_FORMAT_ND);
    const auto indices = TensorDesc({2, 1}, ACL_INT64, ACL_FORMAT_ND);
    const auto updates = TensorDesc({2, 8}, dtype, ACL_FORMAT_ND, {16, 1}, 0, {4, 8});
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(var, indices, updates), OUTPUT());
    auto& manager = ErrorManager::GetInstance();
    manager.GenWorkStreamIdDefault();
    (void)manager.GetRawErrorMessages();

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    const auto reports = manager.GetRawErrorMessages();
    const auto firstOpReport = std::find_if(reports.begin(), reports.end(),
                                            [](const auto& item) { return item.error_id.compare(0, 2, "EZ") == 0; });
    ASSERT_NE(firstOpReport, reports.end());
    EXPECT_EQ(firstOpReport->error_id, "EZ1001");
    EXPECT_NE(firstOpReport->error_message.find("HiFloat4 varRef and updates must be contiguous"), std::string::npos);
}

// 覆盖率补齐：老 SoC dtype 列表、超 8 维告警、arch35 非连续（含 size=1 轴）、
// arch22 内部非连续回退 ViewCopy、第二段接口与 l0op AiCore/AiCPU 分支
TEST_F(l2_scatter_nd_update_test, old_soc_dtype_list_branch)
{
    op::SocVersionManager socManager(op::SocVersion::ASCEND910);
    const auto varRef = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    const auto indices = TensorDesc({2, 1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 4);
    const auto updates = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef, indices, updates), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_scatter_nd_update_test, ascend910_93_dtype_list_branch)
{
    op::SocVersionManager socManager(op::SocVersion::ASCEND910_93);
    const auto varRef = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    const auto indices = TensorDesc({2, 1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 4);
    const auto updates = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef, indices, updates), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_scatter_nd_update_test, dim_num_exceeds_eight_logs_warning_and_succeeds)
{
    const auto varRef = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    const auto indices = TensorDesc({1, 1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 1);
    const auto updates = TensorDesc({1, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef, indices, updates), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_scatter_nd_update_test, arch35_noncontiguous_with_unit_axis)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    // view shape {3,1,4}，stride {8,1,1}：IsAxesContiguous 需要跳过 size=1 的中间轴
    const auto varRef = TensorDesc({3, 1, 4}, ACL_FLOAT, ACL_FORMAT_ND, {8, 1, 1}, 0, {6, 1, 4}).ValueRange(0, 1);
    const auto indices = TensorDesc({2, 1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    const auto updates = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef, indices, updates), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_scatter_nd_update_test, arch22_inner_noncontiguous_falls_back_to_view_copy)
{
    // 内部轴非连续，不满足 arch22 仅 stride[0] 非连续的窄子集，走常规 Contiguous+ViewCopy
    const auto varRef = TensorDesc({3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND, {40, 5, 2}, 0, {6, 4, 5}).ValueRange(0, 1);
    const auto indices = TensorDesc({2, 2}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 3);
    const auto updates = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef, indices, updates), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_scatter_nd_update_test, launch_with_null_executor_returns_error)
{
    EXPECT_EQ(aclnnScatterNdUpdate(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_scatter_nd_update_test, hifloat4_contiguous_on_960dt_aicore_branch)
{
    op::NpuArchManager archManager(NpuArch::DAV_9201);
    const auto dtype = static_cast<aclDataType>(Ops::NN::DT_HIFLOAT4);
    const auto varRef = TensorDesc({4, 8}, dtype, ACL_FORMAT_ND);
    const auto indices = TensorDesc({2, 1}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 4);
    const auto updates = TensorDesc({2, 8}, dtype, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnScatterNdUpdate, INPUT(varRef, indices, updates), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}
