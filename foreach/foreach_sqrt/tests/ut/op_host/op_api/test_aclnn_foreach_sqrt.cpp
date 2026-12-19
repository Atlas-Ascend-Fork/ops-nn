/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <vector>
#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_foreach_sqrt.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

TEST(ForeachSqrt, ascend950_non_contiguous_success)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2})});
    auto out = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2})});
    auto ut = OP_API_UT(aclnnForeachSqrt, INPUT(x), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST(ForeachSqrt, ascend950_supported_dtypes_success)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (auto dtype : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        SCOPED_TRACE(static_cast<int>(dtype));
        auto x = TensorListDesc({TensorDesc({2, 3}, dtype, ACL_FORMAT_ND), TensorDesc({4}, dtype, ACL_FORMAT_ND)});
        auto out = TensorListDesc({TensorDesc({2, 3}, dtype, ACL_FORMAT_ND), TensorDesc({4}, dtype, ACL_FORMAT_ND)});
        auto ut = OP_API_UT(aclnnForeachSqrt, INPUT(x), OUTPUT(out));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST(ForeachSqrt, ascend950_empty_list_success)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> list(aclCreateTensorList(nullptr, 0),
                                                                         &aclDestroyTensorList);
    ASSERT_NE(list.get(), nullptr);
    uint64_t workspaceSize = 99;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnForeachSqrtGetWorkspaceSize(list.get(), list.get(), &workspaceSize, &executor), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
}

TEST(ForeachSqrt, ascend950_rejects_null_lists)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto valid = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)}).ToAclType();
    ASSERT_NE(valid.get(), nullptr);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnForeachSqrtGetWorkspaceSize(nullptr, valid.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnForeachSqrtGetWorkspaceSize(valid.get(), nullptr, &workspaceSize, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
}

TEST(ForeachSqrt, ascend950_rejects_null_tensor_entry)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    const aclTensor* entries[] = {nullptr};
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> list(aclCreateTensorList(entries, 1),
                                                                         &aclDestroyTensorList);
    ASSERT_NE(list.get(), nullptr);
    auto valid = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)}).ToAclType();
    ASSERT_NE(valid.get(), nullptr);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnForeachSqrtGetWorkspaceSize(list.get(), valid.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
}

TEST(ForeachSqrt, ascend950_rejects_unsupported_dtype)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND)});
    auto out = TensorListDesc({TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND)});
    auto ut = OP_API_UT(aclnnForeachSqrt, INPUT(x), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST(ForeachSqrt, ascend950_rejects_dtype_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorListDesc(
        {TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND)});
    auto out = TensorListDesc(
        {TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto ut = OP_API_UT(aclnnForeachSqrt, INPUT(x), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto outMismatch = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND)});
    auto xSingle = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto ut2 = OP_API_UT(aclnnForeachSqrt, INPUT(xSingle), OUTPUT(outMismatch));
    EXPECT_EQ(ut2.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST(ForeachSqrt, ascend950_rejects_list_length_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorListDesc(
        {TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto out = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto ut = OP_API_UT(aclnnForeachSqrt, INPUT(x), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST(ForeachSqrt, ascend950_rejects_shape_mismatch)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto out = TensorListDesc({TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto ut = OP_API_UT(aclnnForeachSqrt, INPUT(x), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST(ForeachSqrt, ascend950_rejects_rank_over_limit)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorListDesc({TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 2}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto out = TensorListDesc({TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 2}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto ut = OP_API_UT(aclnnForeachSqrt, INPUT(x), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST(ForeachSqrt, ascend950_rejects_private_format)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_NC1HWC0)});
    auto out = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_NC1HWC0)});
    auto ut = OP_API_UT(aclnnForeachSqrt, INPUT(x), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST(ForeachSqrt, unsupported_arch_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND310P);
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto out = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)});
    auto ut = OP_API_UT(aclnnForeachSqrt, INPUT(x), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}
