/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include <float.h>
#include "gtest/gtest.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../../../../op_host/op_api/aclnn_foreach_abs.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;

class l2_foreach_abs_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "foreach_abs_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "foreach_abs_test TearDown" << endl; }
};

// support non-contiguous input and output
TEST_F(l2_foreach_abs_test, ascend910B2_foreach_abs_test_non_contiguous)
{
    vector<int64_t> selfDims = {2, 4};
    vector<int64_t> outDims = {2, 4};
    auto x = TensorDesc(selfDims, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).ValueRange(-1, 1);
    auto out = TensorDesc(outDims, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachAbs, INPUT(xList), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

TEST_F(l2_foreach_abs_test, reports_private_format_on_the_offending_parameter)
{
    op::NpuArchManager platform(NpuArch::DAV_3510);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    const auto valid = TensorDesc({1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    const auto invalid = TensorDesc({1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);

    for (bool invalidInput : {true, false}) {
        manager.GenWorkStreamIdDefault();
        (void)manager.GetRawErrorMessages();
        auto x = TensorListDesc({valid, invalidInput ? invalid : valid});
        auto out = TensorListDesc({valid, invalidInput ? valid : invalid});
        auto ut = OP_API_UT(aclnnForeachAbs, INPUT(x), OUTPUT(out));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

        std::vector<ErrorManager::ErrorItem> reports;
        for (const auto& error : manager.GetRawErrorMessages()) {
            if (error.error_id.compare(0, 2, "EZ") == 0 || error.error_id == "161002") {
                reports.push_back(error);
            }
        }
        ASSERT_EQ(reports.size(), 1U);
        EXPECT_EQ(reports[0].error_id, "EZ0035");
        EXPECT_EQ(reports[0].args_map.at("param_name"), invalidInput ? "x[1]" : "out[1]");
        EXPECT_EQ(reports[0].args_map.at("incorrect_format"), "NC1HWC0");
    }
}

TEST_F(l2_foreach_abs_test, unsupported_platform_rejected)
{
    op::SocVersionManager soc(op::SocVersion::ASCEND310P);
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});
    auto ut = OP_API_UT(aclnnForeachAbs, INPUT(xList), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_foreach_abs_test, inconsistent_dtype_in_list_rejected)
{
    op::NpuArchManager platform(NpuArch::DAV_3510);
    auto x0 = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x1 = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto out0 = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out1 = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnForeachAbs, INPUT(TensorListDesc({x0, x1})), OUTPUT(TensorListDesc({out0, out1})));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_foreach_abs_test, out_dtype_mismatch_rejected)
{
    op::NpuArchManager platform(NpuArch::DAV_3510);
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnForeachAbs, INPUT(TensorListDesc({x})), OUTPUT(TensorListDesc({out})));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_foreach_abs_test, list_size_mismatch_rejected)
{
    op::NpuArchManager platform(NpuArch::DAV_3510);
    auto x0 = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x1 = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out0 = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnForeachAbs, INPUT(TensorListDesc({x0, x1})), OUTPUT(TensorListDesc({out0})));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_foreach_abs_test, shape_mismatch_rejected)
{
    op::NpuArchManager platform(NpuArch::DAV_3510);
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnForeachAbs, INPUT(TensorListDesc({x})), OUTPUT(TensorListDesc({out})));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_foreach_abs_test, rank_exceeds_max_rejected)
{
    op::NpuArchManager platform(NpuArch::DAV_3510);
    auto x = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnForeachAbs, INPUT(TensorListDesc({x})), OUTPUT(TensorListDesc({out})));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_foreach_abs_test, null_tensor_list_rejected)
{
    auto x = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnForeachAbs, INPUT((aclTensorList*)nullptr), OUTPUT(TensorListDesc({x})));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_foreach_abs_test, launch_null_executor)
{
    EXPECT_NE(aclnnForeachAbs(nullptr, 0, nullptr, nullptr), ACL_SUCCESS);
}
