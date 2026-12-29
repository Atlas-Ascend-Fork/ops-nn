/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_foreach_add_list.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

namespace {
aclnnStatus CheckInt64Inputs(aclDataType alphaType)
{
    auto x1 = TensorListDesc({TensorDesc({33}, ACL_INT64, ACL_FORMAT_ND)});
    auto x2 = TensorListDesc({TensorDesc({33}, ACL_INT64, ACL_FORMAT_ND)});
    auto alpha = TensorDesc({1}, alphaType, ACL_FORMAT_ND);
    auto out = TensorListDesc({TensorDesc({33}, ACL_INT64, ACL_FORMAT_ND)});
    auto ut = OP_API_UT(aclnnForeachAddList, INPUT(x1, x2, alpha), OUTPUT(out));
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}
} // namespace

TEST(ForeachAddList, ascend950_int64_alpha_types)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    EXPECT_EQ(CheckInt64Inputs(ACL_INT32), ACLNN_SUCCESS);
    EXPECT_EQ(CheckInt64Inputs(ACL_INT64), ACLNN_SUCCESS);
    EXPECT_EQ(CheckInt64Inputs(ACL_FLOAT), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckInt64Inputs(ACL_INT16), ACLNN_ERR_PARAM_INVALID);
}

TEST(ForeachAddList, ascend910b_rejects_int64_inputs)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND910B);
    EXPECT_EQ(CheckInt64Inputs(ACL_INT32), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckInt64Inputs(ACL_INT64), ACLNN_ERR_PARAM_INVALID);
}
