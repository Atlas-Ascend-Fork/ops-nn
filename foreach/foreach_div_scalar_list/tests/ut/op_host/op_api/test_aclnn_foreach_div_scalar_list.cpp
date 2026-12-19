/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "../../../../op_host/op_api/aclnn_foreach_div_scalar_list.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "opdev/platform.h"

TEST(ForeachDivScalarList, ascend910B2_non_contiguous_input_output)
{
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 1, {9})}).ToAclType();
    auto out = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 1, {9})}).ToAclType();
    auto scalar = ScalarDesc(2.0f).ToAclType();
    const aclScalar* values[] = {scalar.release()};
    auto scalars = aclCreateScalarList(values, 1);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnForeachDivScalarListGetWorkspaceSize(x.get(), scalars, out.get(), &workspaceSize, &executor),
              ACLNN_SUCCESS);
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    aclDestroyScalarList(scalars);
}

TEST(ForeachDivScalarList, ascend910B2_scalar_count_over_limit)
{
    auto x = TensorListDesc({TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND)}).ToAclType();
    auto out = TensorListDesc({TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND)}).ToAclType();
    std::vector<const aclScalar*> values;
    values.reserve(257);
    for (size_t i = 0; i < 257; ++i) {
        auto scalar = ScalarDesc(2.0f).ToAclType();
        ASSERT_NE(scalar.get(), nullptr);
        values.push_back(scalar.release());
    }
    auto scalars = aclCreateScalarList(values.data(), values.size());
    ASSERT_NE(scalars, nullptr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnForeachDivScalarListGetWorkspaceSize(x.get(), scalars, out.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    aclDestroyScalarList(scalars);
}

TEST(ForeachDivScalarList, ascend950_supported_dtypes)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    for (auto dtype : {ACL_FLOAT, ACL_FLOAT16, ACL_BF16}) {
        SCOPED_TRACE(static_cast<int>(dtype));
        auto x = TensorListDesc({TensorDesc({2, 4}, dtype, ACL_FORMAT_ND)}).ToAclType();
        auto out = TensorListDesc({TensorDesc({2, 4}, dtype, ACL_FORMAT_ND)}).ToAclType();
        auto scalar = ScalarDesc(2.0f).ToAclType();
        const aclScalar* values[] = {scalar.release()};
        auto scalars = aclCreateScalarList(values, 1);
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(aclnnForeachDivScalarListGetWorkspaceSize(x.get(), scalars, out.get(), &workspaceSize, &executor),
                  ACLNN_SUCCESS);
        if (executor != nullptr) {
            aclDestroyAclOpExecutor(executor);
        }
        aclDestroyScalarList(scalars);
    }
}

TEST(ForeachDivScalarList, ascend950_dtype_mismatch_rejected)
{
    op::SocVersionManager versionManager(op::SocVersion::ASCEND950);
    auto x = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND)}).ToAclType();
    auto out = TensorListDesc({TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND)}).ToAclType();
    auto scalar = ScalarDesc(2.0f).ToAclType();
    const aclScalar* values[] = {scalar.release()};
    auto scalars = aclCreateScalarList(values, 1);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnForeachDivScalarListGetWorkspaceSize(x.get(), scalars, out.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
    if (executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    aclDestroyScalarList(scalars);
}
