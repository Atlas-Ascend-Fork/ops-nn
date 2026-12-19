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
#include "../../../../op_host/op_api/aclnn_foreach_add_scalar.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;

class l2_foreach_add_scalar_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "foreach_add_scalar_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "foreach_add_scalar_test TearDown" << endl; }
};

// support non-contiguous input and output
TEST_F(l2_foreach_add_scalar_test, ascend910B2_foreach_add_scalar_test_non_contiguous)
{
    vector<int64_t> selfDims = {2, 4};
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    vector<int64_t> outDims = {2, 4};
    auto x = TensorDesc(selfDims, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).ValueRange(-1, 1);
    auto out = TensorDesc(outDims, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2}).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachAddScalar, INPUT(xList, scalar), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// x 与 out 的 tensorList 长度不一致：应返回 161002
TEST_F(l2_foreach_add_scalar_test, ascend910B2_foreach_add_scalar_test_list_length_mismatch)
{
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto x = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto xList = TensorListDesc({x, x});
    auto outList = TensorListDesc({out});

    auto ut = OP_API_UT(aclnnForeachAddScalar, INPUT(xList, scalar), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_foreach_add_scalar_test, ascend910B2_foreach_add_scalar_test_tensor_count_over_limit)
{
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 2);
    auto x = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xList = TensorListDesc(257, x);
    auto outList = TensorListDesc(257, out);

    auto ut = OP_API_UT(aclnnForeachAddScalar, INPUT(xList, scalar), OUTPUT(outList));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_foreach_add_scalar_test, ascend950_supported_dtypes)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    struct Case {
        aclDataType xType;
        aclDataType scalarType;
    };
    for (auto c : {Case{ACL_FLOAT, ACL_FLOAT}, Case{ACL_FLOAT16, ACL_FLOAT16}, Case{ACL_BF16, ACL_FLOAT},
                   Case{ACL_INT32, ACL_INT32}}) {
        SCOPED_TRACE(static_cast<int>(c.xType));
        auto x = TensorListDesc({TensorDesc({2, 4}, c.xType, ACL_FORMAT_ND)});
        auto scalar = TensorDesc({1}, c.scalarType, ACL_FORMAT_ND);
        auto out = TensorListDesc({TensorDesc({2, 4}, c.xType, ACL_FORMAT_ND)});
        auto ut = OP_API_UT(aclnnForeachAddScalar, INPUT(x, scalar), OUTPUT(out));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST_F(l2_foreach_add_scalar_test, ascend950_float16_rejects_float32_scalar)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND)});
    auto scalar = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND)});
    auto ut = OP_API_UT(aclnnForeachAddScalar, INPUT(x, scalar), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}
