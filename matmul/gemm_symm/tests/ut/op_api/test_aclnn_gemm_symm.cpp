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
#include <memory>
#include <gtest/gtest.h>

#include "../../../op_api/aclnn_gemm_symm.h"
#include "aclnn/acl_meta.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/op_errno.h"
#include "opdev/platform.h"

namespace {

constexpr int64_t kAboveDimLimit = static_cast<int64_t>(INT32_MAX) + 1;

void ExpectWorkspaceStatus(const TensorDesc& aDesc, const TensorDesc& bDesc, const TensorDesc& outputDesc,
                           aclnnStatus expectedStatus, const char* fillMode = "full")
{
    op::SocVersionManager socVersionManager(op::SocVersion::ASCEND950);
    const auto a = aDesc.ToAclType();
    const auto b = bDesc.ToAclType();
    const auto c = outputDesc.ToAclType();
    const auto y = outputDesc.ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const auto status = aclnnGemmSymmGetWorkspaceSize(a.get(), b.get(), c.get(), y.get(), nullptr, nullptr, false,
                                                      false, false, fillMode, "out", 0, &workspaceSize, &executor);
    const std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)> executorGuard(executor,
                                                                                           aclDestroyAclOpExecutor);

    EXPECT_EQ(status, expectedStatus);
    EXPECT_EQ(executor != nullptr, expectedStatus == ACLNN_SUCCESS);
}

} // namespace

TEST(GemmSymmApiTest, AcceptDefaultFillMode)
{
    ExpectWorkspaceStatus(TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), ACLNN_SUCCESS, nullptr);
}

TEST(GemmSymmApiTest, RejectTriangularFillMode)
{
    ExpectWorkspaceStatus(TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), ACLNN_ERR_PARAM_INVALID, "up");
}

TEST(GemmSymmApiTest, AcceptKAtInt32Max)
{
    ExpectWorkspaceStatus(TensorDesc({1, INT32_MAX}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({INT32_MAX, 1}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({1, 1}, ACL_FLOAT16, ACL_FORMAT_ND), ACLNN_SUCCESS);
}

TEST(GemmSymmApiTest, RejectKAboveInt32Max)
{
    for (const int64_t k : {kAboveDimLimit, int64_t{1} << 32}) {
        SCOPED_TRACE(k);
        ExpectWorkspaceStatus(TensorDesc({1, k}, ACL_FLOAT16, ACL_FORMAT_ND),
                              TensorDesc({k, 1}, ACL_FLOAT16, ACL_FORMAT_ND),
                              TensorDesc({1, 1}, ACL_FLOAT16, ACL_FORMAT_ND), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST(GemmSymmApiTest, RejectMAboveInt32Max)
{
    // Use a view over one element to describe the large square output.
    const TensorDesc output({kAboveDimLimit, kAboveDimLimit}, ACL_FLOAT16, ACL_FORMAT_ND, {0, 0}, 0, {1, 1});
    ExpectWorkspaceStatus(TensorDesc({kAboveDimLimit, 1}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({1, kAboveDimLimit}, ACL_FLOAT16, ACL_FORMAT_ND), output, ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, RejectBatchAboveInt32Max)
{
    const TensorDesc desc({kAboveDimLimit, 1, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(desc, desc, desc, ACLNN_ERR_PARAM_INVALID);
}
